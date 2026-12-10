"""Pure-PyTorch PPO trainer with Gen 1 Potential-Based Reward Shaping (PBRS)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from poke_harness.agents.nn_model import PolicyNet
from poke_harness.core.features import (
    FEATURE_DIM_V4,
    HISTORY_FEAT_DIM,
    HISTORY_SLOTS,
    PRIV_DIM,
)
from poke_harness.core.state import BattleState

# PBRS audit constants:
# - FRZ is weighted above SLP (0.08 >= 0.06) because Gen 1 freeze is effectively a permanent KO.
# - Potential is clipped to [-0.35, 0.35] to keep shaping bounded well below terminal +-1.0.
_ALIVE_WEIGHT = 0.05
_HP_WEIGHT = 0.08
_POTENTIAL_CLIP = 0.35
_STATUS_WEIGHTS: dict[str, float] = {
    "SLP": 0.06,
    "FRZ": 0.08,
    "PAR": 0.035,
    "BRN": 0.02,
    "PSN": 0.02,
    "TOX": 0.02,
}


def _status_weight(status: str | None) -> float:
    """Return Gen 1 status severity weight for PBRS potential."""
    if status is None:
        return 0.0
    return _STATUS_WEIGHTS.get(status.strip().upper(), 0.0)


def _opp_bench_status_weight(pokemon: object) -> float:
    """Return Gen 1 status severity weight for an opponent bench Pokemon."""
    status = getattr(pokemon, "status", None)
    if status is not None:
        return _status_weight(status)
    if getattr(pokemon, "is_incapacitated", False):
        return _STATUS_WEIGHTS["SLP"]
    if getattr(pokemon, "is_paralyzed", False):
        return _STATUS_WEIGHTS["PAR"]
    return 0.0


def compute_board_potential(state: BattleState) -> float:
    """Compute bounded Gen 1 board potential ``Phi(s)`` in ``[-0.35, 0.35]``."""
    my_active_alive = (
        1 if (state.my_active is not None and state.my_active.hp_fraction > 0.0) else 0
    )
    my_remaining = my_active_alive + sum(1 for p in state.my_bench if not p.fainted)
    opponent_remaining = state.opponent_remaining_pokemon
    alive_term = _ALIVE_WEIGHT * (my_remaining - opponent_remaining)

    my_hp = float(state.my_active.hp_fraction) if state.my_active is not None else 0.0
    opp_hp = (
        float(state.opponent_active.hp_fraction)
        if state.opponent_active is not None
        else 0.0
    )
    hp_term = _HP_WEIGHT * (my_hp - opp_hp)

    my_status = state.my_active.status if state.my_active is not None else None
    opp_status = (
        state.opponent_active.status if state.opponent_active is not None else None
    )
    status_term = _status_weight(opp_status) - _status_weight(my_status)

    potential = alive_term + hp_term + status_term
    return float(max(-_POTENTIAL_CLIP, min(_POTENTIAL_CLIP, potential)))


def compute_team_board_potential(state: BattleState) -> float:
    """Compute bounded team-wide Gen 1 board potential ``Phi(s)`` in ``[-0.35, 0.35]``."""
    my_active_alive = (
        1 if (state.my_active is not None and state.my_active.hp_fraction > 0.0) else 0
    )
    my_remaining = my_active_alive + sum(1 for p in state.my_bench if not p.fainted)
    alive_term = _ALIVE_WEIGHT * (my_remaining - state.opponent_remaining_pokemon)

    my_hp_sum = (
        float(state.my_active.hp_fraction) if state.my_active is not None else 0.0
    ) + sum(float(p.hp_fraction) for p in state.my_bench if not p.fainted)
    opp_known_hp = (
        (
            float(state.opponent_active.hp_fraction)
            if state.opponent_active is not None
            else 0.0
        )
        + sum(float(p.hp_fraction) for p in state.opponent_bench if not p.is_fainted)
        + float(state.opp_unrevealed_count) * 1.0
    )
    hp_term = 0.035 * (my_hp_sum - opp_known_hp)

    my_active_status = state.my_active.status if state.my_active is not None else None
    opp_active_status = (
        state.opponent_active.status if state.opponent_active is not None else None
    )
    my_status_pen = _status_weight(my_active_status) + 0.7 * sum(
        _status_weight(p.status) for p in state.my_bench if not p.fainted
    )
    opp_status_pen = _status_weight(opp_active_status) + 0.7 * sum(
        _opp_bench_status_weight(p) for p in state.opponent_bench if not p.is_fainted
    )
    status_term = opp_status_pen - my_status_pen

    potential = alive_term + hp_term + status_term
    return float(max(-_POTENTIAL_CLIP, min(_POTENTIAL_CLIP, potential)))


def resolve_device(device: str) -> str:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda'`` into a concrete PyTorch device string."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but CUDA is not available.")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device={device!r}; expected 'auto', 'cpu', or 'cuda'.")


def compute_turn_reward(
    prev_state: BattleState | None,
    curr_state: BattleState,
    battle_finished: bool,
    won: bool | None,
    shaping_weight: float = 1.0,
    shaping_scale: float = 1.0,
    pbrs_mode: str = "basic",
) -> float:
    """Compute PBRS-shaped turn reward plus terminal win/loss signal."""
    if pbrs_mode == "basic":
        potential_fn = compute_board_potential
    elif pbrs_mode == "team":
        potential_fn = compute_team_board_potential
    else:
        raise ValueError(
            f"Unsupported pbrs_mode={pbrs_mode!r}; expected 'basic' or 'team'."
        )
    # Absorbing terminal potential Phi(s_T) = 0.0 (Ng, Harada & Russell 1999)
    # prevents double-counting the final KO with the terminal +-1.0 reward.
    if prev_state is not None:
        curr_potential = 0.0 if battle_finished else potential_fn(curr_state)
        shaping = (
            shaping_weight
            * shaping_scale
            * (curr_potential - potential_fn(prev_state))
        )
    else:
        shaping = 0.0
    if battle_finished and won is True:
        terminal = 1.0
    elif battle_finished and won is False:
        terminal = -1.0
    else:
        terminal = 0.0
    return float(shaping + terminal)


@dataclass
class PPOConfig:
    """Hyperparameters for PPO training and PBRS reward shaping."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    batch_size: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    shaping_weight: float = 1.0
    pbrs_mode: str = "basic"
    value_loss_type: str = "mse"
    value_clip_eps: float = 0.0
    value_norm: bool = False
    kl_ref_coef: float = 0.0
    target_kl: float = 0.0
    aux_loss_coef: float = 0.0

    def __post_init__(self) -> None:
        if self.pbrs_mode not in ("basic", "team"):
            raise ValueError(
                f"Unsupported pbrs_mode={self.pbrs_mode!r}; expected 'basic' or 'team'."
            )
        if self.value_loss_type not in ("mse", "huber"):
            raise ValueError(
                f"Unsupported value_loss_type={self.value_loss_type!r}; "
                "expected 'mse' or 'huber'."
            )
        if self.value_clip_eps < 0.0:
            raise ValueError(
                f"value_clip_eps must be >= 0.0, got {self.value_clip_eps}"
            )
        if self.kl_ref_coef < 0.0:
            raise ValueError(f"kl_ref_coef must be >= 0.0, got {self.kl_ref_coef}")
        if self.target_kl < 0.0:
            raise ValueError(f"target_kl must be >= 0.0, got {self.target_kl}")
        if self.aux_loss_coef < 0.0:
            raise ValueError(f"aux_loss_coef must be >= 0.0, got {self.aux_loss_coef}")


@dataclass
class RolloutBatch:
    """Minibatch of rollout tensors yielded by ``RolloutBuffer.iter_minibatches``."""

    obs: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    priv_obs: torch.Tensor | None = None
    old_values: torch.Tensor | None = None
    aux_targets: torch.Tensor | None = None
    aux_mask: torch.Tensor | None = None


class RolloutBuffer:
    """On-policy transition buffer with GAE return/advantage computation."""

    def __init__(self) -> None:
        self._obs: list[np.ndarray] = []
        self._priv_obs: list[np.ndarray | None] = []
        self._masks: list[np.ndarray] = []
        self._actions: list[int] = []
        self._log_probs: list[float] = []
        self._rewards: list[float] = []
        self._values: list[float] = []
        self._dones: list[bool] = []
        self.returns: np.ndarray | None = None
        self.advantages: np.ndarray | None = None

    def add(
        self,
        obs: np.ndarray,
        mask: np.ndarray | list[bool],
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        priv_obs: np.ndarray | None = None,
    ) -> None:
        """Append a single transition to the rollout buffer."""
        self._obs.append(np.asarray(obs, dtype=np.float32))
        self._priv_obs.append(
            None if priv_obs is None else np.asarray(priv_obs, dtype=np.float32)
        )
        self._masks.append(np.asarray(mask, dtype=bool))
        self._actions.append(int(action))
        self._log_probs.append(float(log_prob))
        self._rewards.append(float(reward))
        self._values.append(float(value))
        self._dones.append(bool(done))
        self.returns = None
        self.advantages = None

    def __len__(self) -> int:
        return len(self._rewards)

    def clear(self) -> None:
        """Remove all stored transitions and cached GAE arrays."""
        self._obs.clear()
        self._priv_obs.clear()
        self._masks.clear()
        self._actions.clear()
        self._log_probs.clear()
        self._rewards.clear()
        self._values.clear()
        self._dones.clear()
        self.returns = None
        self.advantages = None

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns, normalizing advantages when len > 1."""
        n = len(self)
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            self.returns = empty
            self.advantages = empty.copy()
            return self.returns, self.advantages

        rewards = np.asarray(self._rewards, dtype=np.float64)
        values = np.asarray(self._values, dtype=np.float64)
        dones = np.asarray(self._dones, dtype=bool)
        advantages = np.zeros(n, dtype=np.float64)

        last_gae = 0.0
        for t in range(n - 1, -1, -1):
            next_non_terminal = 0.0 if dones[t] else 1.0
            next_value = float(last_value) if t == n - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        if n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.returns = returns.astype(np.float32)
        self.advantages = advantages.astype(np.float32)
        return self.returns, self.advantages

    def iter_minibatches(self, batch_size: int) -> Iterator[RolloutBatch]:
        """Yield shuffled ``RolloutBatch`` minibatches as PyTorch tensors."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.returns is None or self.advantages is None:
            raise RuntimeError(
                "compute_returns_and_advantages must be called before iter_minibatches"
            )

        n = len(self)
        if n == 0:
            return

        obs_arr = np.stack(self._obs).astype(np.float32, copy=False)
        has_priv = any(p is not None for p in self._priv_obs)
        if has_priv:
            priv_arr = np.stack(
                [
                    np.zeros(PRIV_DIM, dtype=np.float32) if p is None else p
                    for p in self._priv_obs
                ]
            ).astype(np.float32, copy=False)
        else:
            priv_arr = None
        masks_arr = np.stack(self._masks).astype(bool, copy=False)
        actions_arr = np.asarray(self._actions, dtype=np.int64)
        log_probs_arr = np.asarray(self._log_probs, dtype=np.float32)
        values_arr = np.asarray(self._values, dtype=np.float32)

        hist_total = HISTORY_SLOTS * HISTORY_FEAT_DIM
        aux_targets_arr: np.ndarray | None = None
        aux_mask_arr: np.ndarray | None = None
        if obs_arr.shape[1] >= FEATURE_DIM_V4:
            hist0_start = obs_arr.shape[1] - hist_total
            aux_targets_arr = np.zeros((n, 2), dtype=np.float32)
            aux_mask_arr = np.zeros(n, dtype=bool)
            if n > 1:
                dones_arr = np.asarray(self._dones, dtype=bool)
                same_ep = ~dones_arr[:-1]
                curr_not_force_switch = obs_arr[:-1, 0] < 0.5
                next_not_force_switch = obs_arr[1:, 0] < 0.5
                next_hist_exists = obs_arr[1:, hist0_start] > 0.5
                valid = (
                    same_ep
                    & curr_not_force_switch
                    & next_not_force_switch
                    & next_hist_exists
                )
                aux_mask_arr[:-1] = valid
                aux_targets_arr[:-1, 0] = np.where(
                    valid, np.clip(obs_arr[1:, hist0_start + 5], 0.0, 1.0), 0.0
                )
                aux_targets_arr[:-1, 1] = np.where(
                    valid, np.clip(obs_arr[1:, hist0_start + 8], 0.0, 1.0), 0.0
                )

        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield RolloutBatch(
                obs=torch.as_tensor(obs_arr[batch_idx], dtype=torch.float32),
                masks=torch.as_tensor(masks_arr[batch_idx], dtype=torch.bool),
                actions=torch.as_tensor(actions_arr[batch_idx], dtype=torch.int64),
                old_log_probs=torch.as_tensor(
                    log_probs_arr[batch_idx], dtype=torch.float32
                ),
                returns=torch.as_tensor(self.returns[batch_idx], dtype=torch.float32),
                advantages=torch.as_tensor(
                    self.advantages[batch_idx], dtype=torch.float32
                ),
                priv_obs=(
                    torch.as_tensor(priv_arr[batch_idx], dtype=torch.float32)
                    if priv_arr is not None
                    else None
                ),
                old_values=torch.as_tensor(values_arr[batch_idx], dtype=torch.float32),
                aux_targets=(
                    torch.as_tensor(aux_targets_arr[batch_idx], dtype=torch.float32)
                    if aux_targets_arr is not None
                    else None
                ),
                aux_mask=(
                    torch.as_tensor(aux_mask_arr[batch_idx], dtype=torch.bool)
                    if aux_mask_arr is not None
                    else None
                ),
            )


def _elementwise_value_loss(
    pred: torch.Tensor, target: torch.Tensor, loss_type: str
) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, reduction="none", delta=0.5)
    return (pred - target).pow(2)


class PPOTrainer:
    """Clipped-surrogate PPO optimizer over Actor-Critic policies."""

    def __init__(
        self,
        model: PolicyNet,
        config: PPOConfig | None = None,
        device: str = "cpu",
        ref_model: PolicyNet | None = None,
    ) -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if ref_model is not None:
            if ref_model is model:
                raise ValueError(
                    "ref_model must be a separate frozen model instance, not model itself."
                )
            self.ref_model: PolicyNet | None = ref_model.to(self.device)
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)
        else:
            self.ref_model = None
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            eps=1e-5,
        )
        self._ret_mean: float = 0.0
        self._ret_var: float = 1.0
        self._ret_m2: float = 0.0
        self._ret_count: int = 0

    def _update_return_stats(self, returns: np.ndarray | torch.Tensor) -> float:
        """Update Welford running return statistics and return clamped std >= 0.1."""
        raw = returns.detach().cpu().numpy() if isinstance(returns, torch.Tensor) else returns
        arr = np.asarray(raw, dtype=np.float64).ravel()
        n = int(arr.size)
        if n == 0:
            return max(0.1, float(np.sqrt(max(self._ret_var, 0.0))))
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_m2 = batch_var * n
        if self._ret_count == 0:
            self._ret_mean = batch_mean
            self._ret_m2 = batch_m2
            self._ret_count = n
        else:
            total = self._ret_count + n
            delta = batch_mean - self._ret_mean
            self._ret_mean = self._ret_mean + delta * (n / total)
            self._ret_m2 = (
                self._ret_m2
                + batch_m2
                + (delta * delta) * (self._ret_count * n / total)
            )
            self._ret_count = total
        self._ret_var = self._ret_m2 / max(1, self._ret_count)
        return max(0.1, float(np.sqrt(max(self._ret_var, 0.0))))

    def update(self, buffer: RolloutBuffer, last_value: float = 0.0) -> dict[str, float]:
        """Run PPO epochs over ``buffer`` and return mean loss/entropy metrics."""
        if len(buffer) == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "total_loss": 0.0,
                "kl_ref": 0.0,
                "approx_kl": 0.0,
                "aux_loss": 0.0,
            }

        if buffer.returns is None or buffer.advantages is None:
            buffer.compute_returns_and_advantages(
                last_value=last_value,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )

        if self.config.value_norm:
            assert buffer.returns is not None
            value_scale = self._update_return_stats(buffer.returns)
        else:
            value_scale = 1.0

        self.model.train()
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        total_losses: list[float] = []
        kl_ref_losses: list[float] = []
        approx_kls: list[float] = []
        aux_losses: list[float] = []

        use_kl_ref = self.ref_model is not None and self.config.kl_ref_coef > 0.0
        use_aux = self.config.aux_loss_coef > 0.0 and bool(
            getattr(self.model, "use_aux_heads", False)
        )

        for _ in range(self.config.epochs):
            epoch_approx_kls: list[float] = []
            for batch in buffer.iter_minibatches(self.config.batch_size):
                obs = batch.obs.to(self.device)
                masks = batch.masks.to(self.device)
                bool_masks = masks.to(dtype=torch.bool)
                actions = batch.actions.to(self.device)
                old_log_probs = batch.old_log_probs.to(self.device)
                returns = batch.returns.to(self.device)
                advantages = batch.advantages.to(self.device)
                privileged_x = (
                    batch.priv_obs.to(self.device)
                    if batch.priv_obs is not None
                    else None
                )

                aux_preds: torch.Tensor | None = None
                if use_aux:
                    logits, values, aux_preds = self.model.forward_with_aux(  # type: ignore[union-attr]
                        obs, privileged_x=privileged_x
                    )
                    if not bool_masks.any(dim=-1).all():
                        raise ValueError(
                            "action_mask must contain at least one legal (True) action per row"
                        )
                    masked_logits = logits.masked_fill(~bool_masks, -1e9)
                    if use_kl_ref:
                        all_log_probs = F.log_softmax(masked_logits, dim=-1)
                        log_probs = all_log_probs.gather(
                            -1, actions.unsqueeze(-1)
                        ).squeeze(-1)
                        probs = torch.exp(all_log_probs)
                        entropy = -torch.where(
                            bool_masks,
                            probs * all_log_probs,
                            torch.zeros_like(all_log_probs),
                        ).sum(dim=-1)
                    else:
                        dist = Categorical(logits=masked_logits)
                        log_probs = dist.log_prob(actions)
                        entropy = dist.entropy()
                elif use_kl_ref:
                    logits, values = self.model(obs, privileged_x=privileged_x)
                    if not bool_masks.any(dim=-1).all():
                        raise ValueError(
                            "action_mask must contain at least one legal (True) action per row"
                        )
                    masked_logits = logits.masked_fill(~bool_masks, -1e9)
                    all_log_probs = F.log_softmax(masked_logits, dim=-1)
                    log_probs = all_log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                    probs = torch.exp(all_log_probs)
                    entropy = -torch.where(
                        bool_masks,
                        probs * all_log_probs,
                        torch.zeros_like(all_log_probs),
                    ).sum(dim=-1)
                else:
                    log_probs, entropy, values = self.model.evaluate_actions(
                        obs, masks, actions, privileged_x=privileged_x
                    )

                log_ratio = log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.config.clip_eps,
                        1.0 + self.config.clip_eps,
                    )
                    * advantages
                )
                decision_mask = bool_masks.sum(dim=-1) > 1.5
                has_decisions = bool(decision_mask.any().item())
                zero = torch.zeros((), device=self.device, dtype=values.dtype)
                if has_decisions:
                    policy_loss = -torch.min(surr1, surr2)[decision_mask].mean()
                    entropy_mean = entropy[decision_mask].mean()
                    approx_kl_t = ((ratio - 1.0) - log_ratio)[decision_mask].mean()
                else:
                    policy_loss = zero
                    entropy_mean = zero
                    approx_kl_t = zero

                if use_kl_ref:
                    assert self.ref_model is not None
                    with torch.inference_mode():
                        ref_logits, _ = self.ref_model(obs)
                        ref_masked_logits = ref_logits.masked_fill(~bool_masks, -1e9)
                        ref_log_probs = F.log_softmax(ref_masked_logits, dim=-1)
                    kl_per_sample = torch.where(
                        bool_masks,
                        probs * (all_log_probs - ref_log_probs),
                        torch.zeros_like(all_log_probs),
                    ).sum(dim=-1)
                    kl_ref_loss = (
                        kl_per_sample[decision_mask].mean() if has_decisions else zero
                    )
                else:
                    kl_ref_loss = zero

                v_loss_unclipped = _elementwise_value_loss(
                    values / value_scale,
                    returns / value_scale,
                    self.config.value_loss_type,
                )
                if self.config.value_clip_eps > 0.0 and batch.old_values is not None:
                    old_values = batch.old_values.to(self.device)
                    values_clipped = old_values + torch.clamp(
                        values - old_values,
                        -self.config.value_clip_eps,
                        self.config.value_clip_eps,
                    )
                    v_loss_clipped = _elementwise_value_loss(
                        values_clipped / value_scale,
                        returns / value_scale,
                        self.config.value_loss_type,
                    )
                    value_loss = torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = v_loss_unclipped.mean()

                if (
                    use_aux
                    and aux_preds is not None
                    and batch.aux_targets is not None
                    and batch.aux_mask is not None
                ):
                    aux_mask = batch.aux_mask.to(self.device)
                    if bool(aux_mask.any().item()):
                        aux_targets = batch.aux_targets.to(self.device)
                        valid_preds = aux_preds[aux_mask]
                        valid_targets = aux_targets[aux_mask]
                        switch_loss = F.binary_cross_entropy_with_logits(
                            valid_preds[:, 0], valid_targets[:, 0]
                        )
                        dmg_loss = F.smooth_l1_loss(
                            torch.sigmoid(valid_preds[:, 1]), valid_targets[:, 1]
                        )
                        aux_loss = switch_loss + dmg_loss
                        has_aux = True
                    else:
                        aux_loss = zero
                        has_aux = False
                else:
                    aux_loss = zero
                    has_aux = False

                total_loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                    + self.config.kl_ref_coef * kl_ref_loss
                    + self.config.aux_loss_coef * aux_loss
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                if has_decisions:
                    policy_losses.append(float(policy_loss.item()))
                    entropies.append(float(entropy_mean.item()))
                    approx_kl_val = float(approx_kl_t.item())
                    approx_kls.append(approx_kl_val)
                    epoch_approx_kls.append(approx_kl_val)
                    if use_kl_ref:
                        kl_ref_losses.append(float(kl_ref_loss.item()))
                if has_aux:
                    aux_losses.append(float(aux_loss.item()))
                value_losses.append(float(value_loss.item()))
                total_losses.append(float(total_loss.item()))

            if (
                self.config.target_kl > 0.0
                and epoch_approx_kls
                and float(np.mean(epoch_approx_kls)) > 1.5 * self.config.target_kl
            ):
                break

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "total_loss": float(np.mean(total_losses)),
            "kl_ref": float(np.mean(kl_ref_losses)) if kl_ref_losses else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "aux_loss": float(np.mean(aux_losses)) if aux_losses else 0.0,
        }
