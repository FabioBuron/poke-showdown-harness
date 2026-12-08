"""Pure-PyTorch PPO trainer with Gen 1 Potential-Based Reward Shaping (PBRS)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from poke_harness.agents.nn_model import PolicyNet
from poke_harness.core.features import PRIV_DIM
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
) -> float:
    """Compute PBRS-shaped turn reward plus terminal win/loss signal."""
    # Absorbing terminal potential Phi(s_T) = 0.0 (Ng, Harada & Russell 1999)
    # prevents double-counting the final KO with the terminal +-1.0 reward.
    if prev_state is not None:
        curr_potential = 0.0 if battle_finished else compute_board_potential(curr_state)
        shaping = (
            shaping_weight
            * shaping_scale
            * (curr_potential - compute_board_potential(prev_state))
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
            )


class PPOTrainer:
    """Clipped-surrogate PPO optimizer over Actor-Critic policies."""

    def __init__(
        self,
        model: PolicyNet,
        config: PPOConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            eps=1e-5,
        )

    def update(self, buffer: RolloutBuffer, last_value: float = 0.0) -> dict[str, float]:
        """Run PPO epochs over ``buffer`` and return mean loss/entropy metrics."""
        if len(buffer) == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "total_loss": 0.0,
            }

        if buffer.returns is None or buffer.advantages is None:
            buffer.compute_returns_and_advantages(
                last_value=last_value,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )

        self.model.train()
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        total_losses: list[float] = []

        for _ in range(self.config.epochs):
            for batch in buffer.iter_minibatches(self.config.batch_size):
                obs = batch.obs.to(self.device)
                masks = batch.masks.to(self.device)
                actions = batch.actions.to(self.device)
                old_log_probs = batch.old_log_probs.to(self.device)
                returns = batch.returns.to(self.device)
                advantages = batch.advantages.to(self.device)
                privileged_x = (
                    batch.priv_obs.to(self.device)
                    if batch.priv_obs is not None
                    else None
                )

                log_probs, entropy, values = self.model.evaluate_actions(
                    obs, masks, actions, privileged_x=privileged_x
                )
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.config.clip_eps,
                        1.0 + self.config.clip_eps,
                    )
                    * advantages
                )
                decision_mask = masks.sum(dim=-1) > 1.5
                has_decisions = bool(decision_mask.any().item())
                if has_decisions:
                    policy_loss = -torch.min(surr1, surr2)[decision_mask].mean()
                    entropy_mean = entropy[decision_mask].mean()
                else:
                    zero = torch.zeros((), device=self.device, dtype=values.dtype)
                    policy_loss = zero
                    entropy_mean = zero
                value_loss = F.mse_loss(values, returns)
                total_loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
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
                value_losses.append(float(value_loss.item()))
                total_losses.append(float(total_loss.item()))

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "total_loss": float(np.mean(total_losses)),
        }
