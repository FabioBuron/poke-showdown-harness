"""CLI training script for pure-PyTorch PPO with Gen 1 PBRS reward shaping."""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import os
import random
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle, Pokemon
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import (
    ActorCriticNet,
    EntityTransformerNet,
    PolicyNet,
    SlotActorCriticNet,
    atomic_backup_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.features import (
    encode_battle_state_for_dim,
    encode_privileged_opponent_team,
)
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    _extract_level,
    cleanup_battle_history,
    extract_battle_state,
)
from poke_harness.training.parallel_rollout import (
    ParallelRolloutCoordinator,
    parse_showdown_ports,
)
from poke_harness.training.ppo import (
    PPOConfig,
    PPOTrainer,
    RolloutBuffer,
    compute_turn_reward,
    resolve_device,
)
from poke_harness.training.selfplay import (
    SelfPlayPoolPlayer,
    SnapshotPool,
    clone_state_dict_cpu,
)

DEFAULT_BATTLE_FORMAT = "gen1randombattle"

PendingTransition = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    float,
    float,
    BattleState,
]

CompletedTransition = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    float,
    float,
    float,
    bool,
]


def compute_linear_scale(
    start: float,
    end: float,
    completed_episodes: int,
    total_episodes: int,
) -> float:
    """Linearly interpolate a scalar schedule from ``start`` to ``end``."""
    progress = min(1.0, max(0.0, completed_episodes / max(1, total_episodes)))
    return float(start + progress * (end - start))


def compute_linear_lr(
    initial_lr: float,
    min_lr: float,
    completed_episodes: int,
    total_episodes: int,
) -> float:
    """Compute linearly annealed learning rate clamped to [min_lr, initial_lr]."""
    progress = min(1.0, max(0.0, completed_episodes / max(1, total_episodes)))
    return initial_lr + progress * (min_lr - initial_lr)


def _parse_hidden_sizes(raw: str) -> tuple[int, ...]:
    """Parse comma-separated positive integer layer widths."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--hidden-sizes must specify at least one integer layer width")
    sizes = tuple(int(part) for part in parts)
    if any(size <= 0 for size in sizes):
        raise ValueError("--hidden-sizes entries must all be positive integers")
    return sizes


def _empty_active_pokemon() -> ActivePokemonState:
    """Return a zeroed ActivePokemonState fallback when active_pokemon is None."""
    return ActivePokemonState(
        species="unknown",
        hp_fraction=0.0,
        types=[],
        status=None,
        boosts={},
        base_speed=0,
    )


def _pokemon_to_bench_state(pokemon: Pokemon) -> BenchPokemonState:
    """Convert a poke-env Pokemon into a minimal BenchPokemonState for terminal PBRS."""
    return BenchPokemonState(
        species=pokemon.species,
        hp_fraction=float(pokemon.current_hp_fraction),
        types=[t.name.lower() for t in pokemon.types if t is not None],
        status=pokemon.status.name.lower() if pokemon.status is not None else None,
        fainted=bool(pokemon.fainted),
        offensive_multiplier=0.0,
        defensive_multiplier=1.0,
        can_switch=False,
    )


def _extract_final_battle_state(battle: AbstractBattle) -> BattleState:
    """Extract BattleState at battle end, handling None active Pokemon gracefully."""
    if battle.active_pokemon is not None and battle.opponent_active_pokemon is not None:
        return extract_battle_state(battle)

    my_active_poke = battle.active_pokemon
    opp_active_poke = battle.opponent_active_pokemon

    my_active = (
        ActivePokemonState(
            species=my_active_poke.species,
            hp_fraction=float(my_active_poke.current_hp_fraction),
            types=[t.name.lower() for t in my_active_poke.types if t is not None],
            status=(
                my_active_poke.status.name.lower()
                if my_active_poke.status is not None
                else None
            ),
            boosts=dict(my_active_poke.boosts),
            base_speed=int((my_active_poke.base_stats or {}).get("spe", 0)),
            level=_extract_level(my_active_poke),
        )
        if my_active_poke is not None
        else _empty_active_pokemon()
    )

    opponent_active = (
        ActivePokemonState(
            species=opp_active_poke.species,
            hp_fraction=float(opp_active_poke.current_hp_fraction),
            types=[t.name.lower() for t in opp_active_poke.types if t is not None],
            status=(
                opp_active_poke.status.name.lower()
                if opp_active_poke.status is not None
                else None
            ),
            boosts=dict(opp_active_poke.boosts),
            base_speed=int((opp_active_poke.base_stats or {}).get("spe", 0)),
            level=_extract_level(opp_active_poke),
        )
        if opp_active_poke is not None
        else _empty_active_pokemon()
    )

    my_bench = [
        _pokemon_to_bench_state(p)
        for p in battle.team.values()
        if p is not my_active_poke
    ]
    total_opp = max(battle.max_team_size or 6, len(battle.opponent_team))
    fainted_opp = sum(1 for p in battle.opponent_team.values() if p.fainted)
    opponent_remaining_pokemon = max(0, total_opp - fainted_opp)

    raw_force_switch = battle.force_switch
    force_switch = (
        any(raw_force_switch)
        if isinstance(raw_force_switch, list)
        else bool(raw_force_switch)
    )

    return BattleState(
        turn=int(battle.turn),
        my_active=my_active,
        my_moves=[],
        my_bench=my_bench,
        opponent_active=opponent_active,
        opponent_remaining_pokemon=opponent_remaining_pokemon,
        force_switch=force_switch,
    )


class PPOTrainingPlayer(Player):
    """poke-env Player that collects on-policy PBRS transitions and trains via PPO."""

    def __init__(
        self,
        trainer: PPOTrainer,
        buffer: RolloutBuffer,
        rollout_steps: int,
        total_episodes: int,
        log_interval: int = 10,
        save_path: str | Path | None = None,
        save_every: int = 50,
        backup_dir: str | Path | None = None,
        initial_lr: float | None = None,
        min_lr: float | None = None,
        selfplay_mode: bool = False,
        pbrs_start: float = 1.0,
        pbrs_end: float = 1.0,
        entropy_start: float | None = None,
        entropy_end: float | None = None,
        kl_ref_start: float | None = None,
        kl_ref_end: float | None = None,
        **kwargs: Any,
    ) -> None:
        self.trainer = trainer
        self.buffer = buffer
        self.rollout_steps = rollout_steps
        self.total_episodes = total_episodes
        self.log_interval = max(1, log_interval)
        self.save_path = Path(save_path) if save_path is not None else None
        self.save_every = save_every
        self.backup_dir = backup_dir
        self.initial_lr = float(
            trainer.config.lr if initial_lr is None else initial_lr
        )
        self.min_lr = float(self.initial_lr if min_lr is None else min_lr)
        self.current_lr = self.initial_lr
        self.selfplay_mode = selfplay_mode
        self.pbrs_start = float(pbrs_start)
        self.pbrs_end = float(pbrs_end)
        self.current_pbrs_scale = self.pbrs_start
        self.entropy_start = float(
            trainer.config.entropy_coef if entropy_start is None else entropy_start
        )
        self.entropy_end = None if entropy_end is None else float(entropy_end)
        self.kl_ref_start = float(
            trainer.config.kl_ref_coef if kl_ref_start is None else kl_ref_start
        )
        self.kl_ref_end = None if kl_ref_end is None else float(kl_ref_end)
        self._start_time = time.monotonic()
        self._pending: dict[str, PendingTransition] = {}
        self._trajectories: dict[str, list[CompletedTransition]] = {}
        self.episodes_finished = 0
        self.updates_completed = 0
        self.total_wins: int = 0
        self._recent_wins: deque[int] = deque(maxlen=50)
        self._anchor_wins: deque[int] = deque(maxlen=100)
        self._pool_wins: deque[int] = deque(maxlen=100)
        self._current_opponent_kind: str | None = None
        self._current_opponent: Player | None = None
        if trainer.device.type != "cpu":
            self._inference_device = torch.device("cpu")
            self._inference_model: PolicyNet = copy.deepcopy(trainer.model).to("cpu")
            self._inference_model.eval()
            for param in self._inference_model.parameters():
                param.requires_grad_(False)
        else:
            self._inference_device = trainer.device
            self._inference_model = trainer.model
        self.last_metrics: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "total_loss": 0.0,
            "kl_ref": 0.0,
            "approx_kl": 0.0,
            "aux_loss": 0.0,
        }
        super().__init__(**kwargs)

    def set_opponent_kind(self, kind: str | None) -> None:
        """Record the active opponent category ('anchor' or 'pool') for win-rate tracking."""
        self._current_opponent_kind = kind

    def set_opponent(self, opponent: Player | None, kind: str | None = None) -> None:
        """Record the active opponent player (for privileged Critic) and category."""
        self._current_opponent = opponent
        self._current_opponent_kind = kind

    def _apply_linear_lr(self) -> float:
        lr = compute_linear_lr(
            self.initial_lr,
            self.min_lr,
            self.episodes_finished,
            self.total_episodes,
        )
        for param_group in self.trainer.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_lr = lr
        return lr

    def _sync_inference_model(self) -> None:
        if self._inference_model is not self.trainer.model:
            self._inference_model.load_state_dict(
                clone_state_dict_cpu(self.trainer.model.state_dict())
            )
            self._inference_model.eval()

    def _apply_schedules(self) -> None:
        self._apply_linear_lr()
        if self.entropy_end is not None:
            self.trainer.config.entropy_coef = compute_linear_scale(
                self.entropy_start,
                self.entropy_end,
                self.episodes_finished,
                self.total_episodes,
            )
        if self.kl_ref_end is not None:
            self.trainer.config.kl_ref_coef = compute_linear_scale(
                self.kl_ref_start,
                self.kl_ref_end,
                self.episodes_finished,
                self.total_episodes,
            )

    def _run_update(self, last_value: float) -> dict[str, float]:
        self._apply_schedules()
        metrics = self.trainer.update(self.buffer, last_value=last_value)
        self.buffer.clear()
        self._sync_inference_model()
        self.last_metrics = metrics
        self.updates_completed += 1
        return metrics

    def _estimate_value(self, obs: np.ndarray) -> float:
        self._inference_model.eval()
        with torch.inference_mode():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self._inference_device
            ).unsqueeze(0)
            _, value_t = self._inference_model(obs_t)
        return float(value_t.item())

    def flush(self) -> dict[str, float] | None:
        """Train on any remaining buffered transitions at the end of training."""
        if len(self.buffer) == 0:
            return None
        return self._run_update(last_value=0.0)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        curr_state = extract_battle_state(battle)
        obs = encode_battle_state_for_dim(curr_state, self.trainer.model.feature_dim)
        opp_battle = (
            self._current_opponent.battles.get(battle.battle_tag)
            if self._current_opponent is not None
            else None
        )
        priv_obs = encode_privileged_opponent_team(battle, opp_battle)
        mask = np.asarray(get_action_mask(battle), dtype=bool)
        shaping_weight = self.trainer.config.shaping_weight
        self.current_pbrs_scale = compute_linear_scale(
            self.pbrs_start,
            self.pbrs_end,
            self.episodes_finished,
            self.total_episodes,
        )

        pending = self._pending.pop(battle.battle_tag, None)
        if pending is not None:
            (
                prev_obs,
                prev_priv_obs,
                prev_mask,
                prev_action,
                prev_log_prob,
                prev_value,
                prev_state,
            ) = pending
            reward = compute_turn_reward(
                prev_state,
                curr_state,
                battle_finished=False,
                won=None,
                shaping_weight=shaping_weight,
                shaping_scale=self.current_pbrs_scale,
                pbrs_mode=self.trainer.config.pbrs_mode,
            )
            self._trajectories.setdefault(battle.battle_tag, []).append(
                (
                    prev_obs,
                    prev_priv_obs,
                    prev_mask,
                    prev_action,
                    prev_log_prob,
                    reward,
                    prev_value,
                    False,
                )
            )

        if not mask.any():
            return self.choose_random_move(battle)

        self._inference_model.eval()
        with torch.inference_mode():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self._inference_device
            ).unsqueeze(0)
            priv_obs_t = torch.as_tensor(
                priv_obs, dtype=torch.float32, device=self._inference_device
            ).unsqueeze(0)
            mask_t = torch.as_tensor(
                mask, dtype=torch.bool, device=self._inference_device
            ).unsqueeze(0)
            action_t, log_prob_t, value_t = self._inference_model.act(
                obs_t,
                mask_t,
                deterministic=False,
                privileged_x=priv_obs_t,
            )

        action_idx = int(action_t.item())
        log_prob = float(log_prob_t.item())
        value = float(value_t.item())

        self._pending[battle.battle_tag] = (
            obs,
            priv_obs,
            mask,
            action_idx,
            log_prob,
            value,
            curr_state,
        )
        return action_index_to_order(battle, action_idx)

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        super()._battle_finished_callback(battle)
        self.episodes_finished += 1
        self.current_pbrs_scale = compute_linear_scale(
            self.pbrs_start,
            self.pbrs_end,
            self.episodes_finished,
            self.total_episodes,
        )
        won = battle.won is True
        win_flag = 1 if won else 0
        self._recent_wins.append(win_flag)
        if self._current_opponent_kind == "anchor":
            self._anchor_wins.append(win_flag)
        elif self._current_opponent_kind == "pool":
            self._pool_wins.append(win_flag)
        if won:
            self.total_wins += 1

        pending = self._pending.pop(battle.battle_tag, None)
        traj = self._trajectories.pop(battle.battle_tag, [])
        if pending is not None:
            (
                prev_obs,
                prev_priv_obs,
                prev_mask,
                prev_action,
                prev_log_prob,
                prev_value,
                prev_state,
            ) = pending
            final_state = _extract_final_battle_state(battle)
            reward = compute_turn_reward(
                prev_state,
                final_state,
                battle_finished=True,
                won=battle.won,
                shaping_weight=self.trainer.config.shaping_weight,
                shaping_scale=self.current_pbrs_scale,
                pbrs_mode=self.trainer.config.pbrs_mode,
            )
            traj.append(
                (
                    prev_obs,
                    prev_priv_obs,
                    prev_mask,
                    prev_action,
                    prev_log_prob,
                    reward,
                    prev_value,
                    True,
                )
            )
        elif traj and not traj[-1][7]:
            (
                last_obs,
                last_priv_obs,
                last_mask,
                last_action,
                last_log_prob,
                last_reward,
                last_value,
                _,
            ) = traj[-1]
            terminal_bonus = 1.0 if battle.won is True else (-1.0 if battle.won is False else 0.0)
            traj[-1] = (
                last_obs,
                last_priv_obs,
                last_mask,
                last_action,
                last_log_prob,
                float(last_reward + terminal_bonus),
                last_value,
                True,
            )

        cleanup_battle_history(getattr(battle, "battle_tag", None))

        for obs_s, priv_s, mask_s, action_s, lp_s, rew_s, val_s, done_s in traj:
            self.buffer.add(
                obs_s,
                mask_s,
                action_s,
                lp_s,
                rew_s,
                val_s,
                done_s,
                priv_obs=priv_s,
            )

        if len(self.buffer) >= self.rollout_steps:
            self._run_update(last_value=0.0)

        saved_milestone = (
            self.save_every > 0
            and self.save_path is not None
            and self.episodes_finished % self.save_every == 0
        )
        if saved_milestone:
            save_checkpoint(self.save_path, self.trainer.model)
            atomic_backup_checkpoint(self.save_path, self.backup_dir)

        is_save_step = self.save_every > 0 and self.episodes_finished % self.save_every == 0
        if (
            self.episodes_finished % self.log_interval == 0
            or is_save_step
            or self.episodes_finished == self.total_episodes
        ):
            recent_wr = (
                sum(self._recent_wins) / len(self._recent_wins)
                if self._recent_wins
                else 0.0
            )
            total_wr = self.total_wins / self.episodes_finished
            elapsed = time.monotonic() - self._start_time
            if self.selfplay_mode:
                anchor_wr_str = (
                    f"{(sum(self._anchor_wins) / len(self._anchor_wins)) * 100:.1f}%"
                    if self._anchor_wins
                    else "n/a"
                )
                pool_wr_str = (
                    f"{(sum(self._pool_wins) / len(self._pool_wins)) * 100:.1f}%"
                    if self._pool_wins
                    else "n/a"
                )
                selfplay_metrics = (
                    f"anchor_wr={anchor_wr_str} | "
                    f"pool_wr={pool_wr_str} | "
                )
            else:
                selfplay_metrics = ""
            kl_ref_metric = (
                f"kl_ref={self.last_metrics.get('kl_ref', 0.0):.4f} | "
                if (
                    self.trainer.config.kl_ref_coef > 0.0
                    or self.last_metrics.get("kl_ref", 0.0) > 0.0
                )
                else ""
            )
            ent_c_metric = (
                f"ent_c={self.trainer.config.entropy_coef:.4f} | "
                if self.entropy_end is not None
                else ""
            )
            pbrs_metric = (
                f"pbrs={self.current_pbrs_scale:.2f} | "
                if (self.selfplay_mode or self.pbrs_start != self.pbrs_end)
                else ""
            )
            aux_metric = (
                f"aux_loss={self.last_metrics.get('aux_loss', 0.0):.4f} | "
                if (
                    self.trainer.config.aux_loss_coef > 0.0
                    or self.last_metrics.get("aux_loss", 0.0) > 0.0
                )
                else ""
            )
            print(
                f"Episode {self.episodes_finished}/{self.total_episodes} | "
                f"{selfplay_metrics}"
                f"recent_wr={recent_wr * 100:.1f}% | "
                f"total_wr={total_wr * 100:.1f}% | "
                f"policy_loss={self.last_metrics['policy_loss']:.4f} | "
                f"value_loss={self.last_metrics['value_loss']:.4f} | "
                f"entropy={self.last_metrics['entropy']:.4f} | "
                f"{kl_ref_metric}"
                f"{aux_metric}"
                f"{ent_c_metric}"
                f"{pbrs_metric}"
                f"lr={self.current_lr:.2e} | "
                f"updates={self.updates_completed} | "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            if saved_milestone:
                print(f"Saved periodic checkpoint to {self.save_path}.", flush=True)


def build_unique_accounts() -> tuple[AccountConfiguration, AccountConfiguration]:
    """Generate unique Showdown trainer and opponent account configurations."""
    tag = uuid.uuid4().hex[:8]
    return (
        AccountConfiguration(f"Tr{tag}", None),
        AccountConfiguration(f"Op{tag}", None),
    )


def build_selfplay_accounts() -> tuple[
    AccountConfiguration, AccountConfiguration, AccountConfiguration
]:
    """Generate unique Showdown trainer, anchor, and self-play pool accounts."""
    tag = uuid.uuid4().hex[:8]
    return (
        AccountConfiguration(f"Tr{tag}", None),
        AccountConfiguration(f"An{tag}", None),
        AccountConfiguration(f"Sp{tag}", None),
    )


def build_or_load_model(
    hidden_sizes: tuple[int, ...],
    init_from: str | Path | None = None,
    device: str = "cpu",
    arch: str = "mlp",
    n_heads: int = 4,
    n_layers: int = 2,
    use_privileged_critic: bool = False,
    use_attn_pool: bool = False,
    use_swiglu: bool = False,
    use_aux_heads: bool = False,
) -> PolicyNet:
    """Create a fresh Actor-Critic model or resume from an existing checkpoint."""
    if init_from is not None:
        model = load_checkpoint(init_from, device=device)
        model.train()
        if isinstance(model, EntityTransformerNet):
            arch_info = (
                f"arch=transformer, d_model={model.d_model}, "
                f"n_heads={model.n_heads}, n_layers={model.n_layers}, "
                f"priv_critic={model.use_privileged_critic}, "
                f"attn_pool={model.use_attn_pool}, swiglu={model.use_swiglu}, "
                f"aux_heads={model.use_aux_heads}"
            )
        elif isinstance(model, SlotActorCriticNet):
            arch_info = f"arch=slot, hidden_dim={model.hidden_dim}"
        else:
            arch_info = f"arch=mlp, hidden_sizes={model.hidden_sizes}"
        print(
            f"Loaded checkpoint from {init_from} "
            f"(input_dim={model.input_dim}, {arch_info}, "
            f"action_dim={model.action_dim}).",
            flush=True,
        )
        return model
    if arch == "transformer":
        return EntityTransformerNet(
            d_model=hidden_sizes[0],
            n_heads=n_heads,
            n_layers=n_layers,
            use_privileged_critic=use_privileged_critic,
            use_attn_pool=use_attn_pool,
            use_swiglu=use_swiglu,
            use_aux_heads=use_aux_heads,
        ).to(device)
    if arch == "slot":
        return SlotActorCriticNet(hidden_dim=hidden_sizes[0]).to(device)
    if arch == "mlp":
        return ActorCriticNet(hidden_sizes=hidden_sizes).to(device)
    raise ValueError(
        f"Unsupported architecture '{arch}'. Expected 'mlp', 'slot', or 'transformer'."
    )


def build_opponent(
    name: str,
    *,
    battle_format: str,
    server_configuration: ServerConfiguration,
    **kwargs: Any,
) -> Player:
    """Instantiate a poke-env opponent player."""
    if name == "random":
        return RandomPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if name == "heuristic":
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if name.startswith("nn:"):
        ckpt_path = name[len("nn:") :]
        if not ckpt_path or not Path(ckpt_path).is_file():
            raise ValueError(f"NN opponent checkpoint not found: {ckpt_path!r}")
        opp_model = load_checkpoint(ckpt_path, device="cpu")
        opp_model.eval()
        for param in opp_model.parameters():
            param.requires_grad_(False)
        return SelfPlayPoolPlayer(
            model=opp_model,
            deterministic=True,
            device="cpu",
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported opponent '{name}'. Expected 'random', 'heuristic', or 'nn:<checkpoint_path>'."
    )


def _resolve_ports(args: argparse.Namespace) -> list[int]:
    """Resolve effective Showdown port list from ``--showdown-ports`` and ``--port``."""
    raw_ports = getattr(args, "showdown_ports", "8001")
    if raw_ports != "8001" or str(args.port) == "8001":
        return parse_showdown_ports(raw_ports)
    return parse_showdown_ports(str(args.port))


def _build_trainer_for_args(args: argparse.Namespace) -> tuple[str, PolicyNet, PPOTrainer]:
    device = resolve_device(args.device)
    print(f"Using device: {device}", flush=True)
    hidden_sizes = _parse_hidden_sizes(args.hidden_sizes)
    model = build_or_load_model(
        hidden_sizes,
        init_from=args.init_from,
        device=device,
        arch=args.arch,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        use_privileged_critic=args.privileged_critic,
        use_attn_pool=args.attn_pool,
        use_swiglu=args.swiglu,
        use_aux_heads=args.aux_heads,
    )
    need_ref = args.kl_ref_coef > 0.0 or (
        args.kl_ref_end is not None and args.kl_ref_end > 0.0
    )
    ref_model: PolicyNet | None = None
    if need_ref:
        if args.kl_ref_model is not None:
            ref_model = load_checkpoint(args.kl_ref_model, device=device)
        else:
            ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    config = PPOConfig(
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        entropy_coef=args.entropy_coef,
        shaping_weight=args.shaping_weight,
        pbrs_mode=args.pbrs_mode,
        value_loss_type=args.value_loss_type,
        value_clip_eps=args.value_clip_eps,
        value_norm=args.value_norm,
        kl_ref_coef=args.kl_ref_coef,
        target_kl=args.target_kl,
        aux_loss_coef=args.aux_loss_coef,
    )
    trainer = PPOTrainer(
        model=model,
        config=config,
        device=device,
        ref_model=ref_model,
    )
    return device, model, trainer


def _run_parallel_training(args: argparse.Namespace, ports: list[int]) -> None:
    _, _, trainer = _build_trainer_for_args(args)
    coordinator = ParallelRolloutCoordinator(
        ports=ports,
        trainer=trainer,
        total_episodes=args.episodes,
        rollout_steps=args.rollout_steps,
        max_concurrent=args.max_concurrent,
        opponent=args.opponent,
        save_path=args.save_path,
        save_every=args.save_every,
        backup_dir=args.backup_dir,
        initial_lr=args.lr,
        min_lr=args.min_lr,
        pbrs_start=args.pbrs_start,
        pbrs_end=args.pbrs_end,
        entropy_start=args.entropy_coef,
        entropy_end=args.entropy_end,
        kl_ref_start=args.kl_ref_coef,
        kl_ref_end=args.kl_ref_end,
        selfplay_chunk=args.selfplay_chunk,
        anchor_prob=args.anchor_prob,
        snapshot_every=args.snapshot_every,
        pool_size=args.pool_size,
        latest_prob=args.latest_prob,
        pool_mode=args.pool_mode,
        pfsp_power=args.pfsp_power,
        selfplay_deterministic=args.selfplay_deterministic,
        seed_pool=args.seed_pool,
        battle_format=DEFAULT_BATTLE_FORMAT,
    )
    coordinator.run()


async def run_training(args: argparse.Namespace) -> None:
    """Run online PPO training against the selected Showdown opponent."""
    ports = _resolve_ports(args)
    if len(ports) > 1:
        _run_parallel_training(args, ports)
        return

    _, model, trainer = _build_trainer_for_args(args)
    buffer = RolloutBuffer()

    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{ports[0]}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
    if args.episodes <= 10:
        log_interval = 1
    elif args.episodes >= 1000:
        log_interval = (
            args.save_every
            if args.save_every > 0
            else max(50, args.episodes // 20)
        )
    else:
        log_interval = min(50, args.save_every) if args.save_every > 0 else 50

    if args.opponent == "selfplay":
        trainer_account, anchor_account, pool_account = build_selfplay_accounts()
        heuristic_opponent = SimpleHeuristicsPlayer(
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=anchor_account,
            max_concurrent_battles=args.max_concurrent,
        )
        pool_opponent = SelfPlayPoolPlayer(
            model=model,
            deterministic=args.selfplay_deterministic,
            device="cpu",
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=pool_account,
            max_concurrent_battles=args.max_concurrent,
        )
        pool = SnapshotPool(
            max_size=args.pool_size,
            latest_prob=args.latest_prob,
            mode=args.pool_mode,
            pfsp_power=args.pfsp_power,
        )
        seen_seed_tags: dict[str, int] = {}
        for seed_path in args.seed_pool:
            seed_model = load_checkpoint(seed_path, device="cpu")
            seed_model.eval()
            for param in seed_model.parameters():
                param.requires_grad_(False)
            base_name = Path(seed_path).name
            count = seen_seed_tags.get(base_name, 0) + 1
            seen_seed_tags[base_name] = count
            seed_tag = f"seed:{base_name}" if count == 1 else f"seed:{base_name}#{count}"
            pool.add(tag=seed_tag, pinned=True, external_model=seed_model)
        pool.add(model.state_dict(), tag="ep0_init", pinned=True)
        opponent = None
    else:
        trainer_account, opponent_account = build_unique_accounts()
        opponent = build_opponent(
            args.opponent,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=opponent_account,
            max_concurrent_battles=args.max_concurrent,
        )
        heuristic_opponent = None
        pool_opponent = None
        pool = None

    player = PPOTrainingPlayer(
        trainer=trainer,
        buffer=buffer,
        rollout_steps=args.rollout_steps,
        total_episodes=args.episodes,
        log_interval=log_interval,
        save_path=args.save_path,
        save_every=args.save_every,
        backup_dir=args.backup_dir,
        initial_lr=args.lr,
        min_lr=args.min_lr,
        selfplay_mode=(args.opponent == "selfplay"),
        pbrs_start=args.pbrs_start,
        pbrs_end=args.pbrs_end,
        entropy_start=args.entropy_coef,
        entropy_end=args.entropy_end,
        kl_ref_start=args.kl_ref_coef,
        kl_ref_end=args.kl_ref_end,
        battle_format=DEFAULT_BATTLE_FORMAT,
        server_configuration=server_config,
        account_configuration=trainer_account,
        max_concurrent_battles=args.max_concurrent,
    )

    try:
        if args.opponent == "selfplay":
            assert heuristic_opponent is not None
            assert pool_opponent is not None
            assert pool is not None
            rng = random.Random()
            next_snapshot_ep = args.snapshot_every
            while player.episodes_finished < args.episodes:
                chunk_n = min(args.selfplay_chunk, args.episodes - player.episodes_finished)
                snap_tag: str | None = None
                if rng.random() < args.anchor_prob:
                    chunk_kind = "anchor"
                    chunk_opponent: Player = heuristic_opponent
                else:
                    snap_tag, snap_entry = pool.sample(rng)
                    if isinstance(snap_entry, dict):
                        pool_opponent.load_snapshot(snap_entry)
                    else:
                        pool_opponent.set_external_model(snap_entry)
                    chunk_kind = "pool"
                    chunk_opponent = pool_opponent
                player.set_opponent(chunk_opponent, chunk_kind)
                wins_before = player.total_wins
                eps_before = player.episodes_finished
                await player.battle_against(chunk_opponent, n_battles=chunk_n)
                if snap_tag is not None:
                    chunk_wins = player.total_wins - wins_before
                    chunk_games = player.episodes_finished - eps_before
                    pool.record_chunk(snap_tag, chunk_wins, chunk_games)
                for p in (player, heuristic_opponent, pool_opponent):
                    if p is not None and hasattr(p, "_battles"):
                        finished_tags = [
                            tag for tag, b in p._battles.items() if b.finished
                        ]
                        for tag in finished_tags:
                            p._battles.pop(tag, None)
                gc.collect()
                while (
                    player.episodes_finished >= next_snapshot_ep
                    and next_snapshot_ep < args.episodes
                ):
                    new_tag = f"ep{player.episodes_finished}"
                    pool.add(model.state_dict(), tag=new_tag)
                    print(
                        f"[Self-Play] Added snapshot '{new_tag}' to pool "
                        f"(size={len(pool)}/{args.pool_size}).",
                        flush=True,
                    )
                    next_snapshot_ep += args.snapshot_every
        else:
            assert opponent is not None
            player.set_opponent(opponent, None)
            await player.battle_against(opponent, n_battles=args.episodes)
    except (KeyboardInterrupt, asyncio.CancelledError):
        player.flush()
        save_checkpoint(args.save_path, model)
        atomic_backup_checkpoint(args.save_path, args.backup_dir)
        print(
            f"\nTraining interrupted at {player.episodes_finished}/{args.episodes} episodes. "
            f"Saved checkpoint to {args.save_path}.",
            flush=True,
        )
        return

    final_metrics = player.flush()
    if final_metrics is not None:
        print(
            f"Final flush update | "
            f"policy_loss={final_metrics['policy_loss']:.4f} | "
            f"value_loss={final_metrics['value_loss']:.4f} | "
            f"entropy={final_metrics['entropy']:.4f} | "
            f"updates={player.updates_completed}",
            flush=True,
        )

    save_checkpoint(args.save_path, model)
    atomic_backup_checkpoint(args.save_path, args.backup_dir)
    print(
        f"Training complete: {player.total_wins}/{player.episodes_finished} wins "
        f"({(player.total_wins / max(1, player.episodes_finished)) * 100:.1f}%). "
        f"Saved checkpoint to {args.save_path}.",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for PPO training."""
    parser = argparse.ArgumentParser(
        description="Train an ActorCriticNet with PPO and Gen 1 PBRS on Pokémon Showdown."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of training battles to play (default: 50).",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="heuristic",
        help="Opponent type ('random', 'heuristic', 'selfplay', or 'nn:<checkpoint_path>', default: 'heuristic').",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=("mlp", "slot", "transformer"),
        default="mlp",
        help="Policy network architecture ('mlp', 'slot', or 'transformer', default: 'mlp').",
    )
    parser.add_argument(
        "--n-heads",
        type=int,
        default=4,
        help="Number of attention heads for transformer arch (default: 4).",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=2,
        help="Number of encoder layers for transformer arch (default: 2).",
    )
    parser.add_argument(
        "--hidden-sizes",
        type=str,
        default="128,128",
        help="Comma-separated hidden layer sizes (default: '128,128').",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=512,
        help="Number of transitions per PPO rollout update (default: 512).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Minibatch size for PPO updates (default: 64).",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.01,
        help="Entropy bonus coefficient for PPO updates (default: 0.01).",
    )
    parser.add_argument(
        "--entropy-end",
        type=float,
        default=None,
        help="Optional final entropy coefficient for linear annealing.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor gamma for GAE/returns (default: 0.99).",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda parameter (default: 0.95).",
    )
    parser.add_argument(
        "--value-loss-type",
        type=str,
        choices=("mse", "huber"),
        default="mse",
        help="Critic loss function ('mse' or 'huber', default: 'mse').",
    )
    parser.add_argument(
        "--value-clip-eps",
        type=float,
        default=0.0,
        help="PPO2 value clipping epsilon (>0 enables value clipping, default: 0.0).",
    )
    parser.add_argument(
        "--kl-ref-coef",
        type=float,
        default=0.0,
        help="KL regularization coefficient toward frozen reference policy (default: 0.0).",
    )
    parser.add_argument(
        "--kl-ref-end",
        type=float,
        default=None,
        help="Optional final KL reference coefficient for linear annealing.",
    )
    parser.add_argument(
        "--kl-ref-model",
        type=str,
        default=None,
        help="Optional checkpoint path for frozen KL reference policy.",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.0,
        help="Optional approx KL early-stopping threshold per update (0 disables, default: 0.0).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=4,
        help="Number of PPO optimization epochs per rollout update (default: 4).",
    )
    parser.add_argument(
        "--shaping-weight",
        type=float,
        default=1.0,
        help="Multiplier for PBRS potential difference reward (default: 1.0).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="models/nn_ppo.pt",
        help="Destination path for saved PyTorch checkpoint (default: 'models/nn_ppo.pt').",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize weights and resume training from.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Save a periodic checkpoint every N episodes (0 disables periodic saves; default: 50).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="Maximum concurrent Showdown battles during training (default: 8).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Initial PPO learning rate (default: 3e-4).",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=3e-5,
        help="Minimum PPO learning rate for linear annealing (default: 3e-5).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SHOWDOWN_PORT", "8001"),
        help="Local Pokémon Showdown port (default: SHOWDOWN_PORT or 8001).",
    )
    parser.add_argument(
        "--showdown-ports",
        type=str,
        default="8001",
        help="Comma-separated Pokémon Showdown ports for multi-shard rollout (default: '8001').",
    )
    parser.add_argument(
        "--anchor-prob",
        type=float,
        default=0.25,
        help="Probability of selecting the heuristic anchor in self-play (default: 0.25).",
    )
    parser.add_argument(
        "--selfplay-chunk",
        type=int,
        default=100,
        help="Number of battles per self-play opponent chunk (default: 100).",
    )
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=500,
        help="Add a policy snapshot to the self-play pool every N episodes (default: 500).",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=12,
        help="Maximum number of snapshots retained in the self-play pool (default: 12).",
    )
    parser.add_argument(
        "--latest-prob",
        type=float,
        default=0.5,
        help="Probability of sampling the latest snapshot from the self-play pool (default: 0.5).",
    )
    parser.add_argument(
        "--selfplay-deterministic",
        action="store_true",
        default=False,
        help="Use deterministic argmax actions for the self-play pool opponent.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device ('auto', 'cpu', or 'cuda', default: 'auto').",
    )
    parser.add_argument(
        "--pbrs-start",
        type=float,
        default=1.0,
        help="Initial PBRS shaping scale at episode 0 (default: 1.0).",
    )
    parser.add_argument(
        "--pbrs-end",
        type=float,
        default=1.0,
        help="Final PBRS shaping scale at total episodes (default: 1.0).",
    )
    parser.add_argument(
        "--pbrs-mode",
        type=str,
        choices=("basic", "team"),
        default="basic",
        help="PBRS potential mode ('basic' or 'team', default: 'basic').",
    )
    parser.add_argument(
        "--value-norm",
        action="store_true",
        default=False,
        help="Enable running return-variance scaling for PPO value loss.",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        default=False,
        help="Enable asymmetric privileged Critic on fresh EntityTransformerNet.",
    )
    parser.add_argument(
        "--attn-pool",
        action="store_true",
        default=False,
        help="Enable masked attention pooling in fresh EntityTransformerNet.",
    )
    parser.add_argument(
        "--swiglu",
        action="store_true",
        default=False,
        help="Enable SwiGLU Transformer blocks in fresh EntityTransformerNet.",
    )
    parser.add_argument(
        "--aux-heads",
        action="store_true",
        default=False,
        help="Enable auxiliary opponent-modeling heads in fresh EntityTransformerNet.",
    )
    parser.add_argument(
        "--aux-loss-coef",
        type=float,
        default=0.0,
        help="Auxiliary opponent-modeling loss coefficient during PPO updates (default: 0.0).",
    )
    parser.add_argument(
        "--pool-mode",
        type=str,
        choices=("uniform", "pfsp"),
        default="pfsp",
        help="Self-play snapshot sampling mode ('uniform' or 'pfsp', default: 'pfsp').",
    )
    parser.add_argument(
        "--pfsp-power",
        type=float,
        default=2.0,
        help="Exponent for PFSP opponent weighting (default: 2.0).",
    )
    parser.add_argument(
        "--seed-pool",
        nargs="*",
        default=[],
        help="Checkpoint paths to load and pin permanently into the self-play pool.",
    )
    parser.add_argument(
        "--backup-dir",
        type=str,
        default=None,
        help="Optional directory for atomic checkpoint backups on periodic/final saves.",
    )
    args = parser.parse_args(argv)
    if args.opponent not in ("random", "heuristic", "selfplay"):
        if not args.opponent.startswith("nn:"):
            parser.error(
                f"Unsupported --opponent {args.opponent!r}; expected 'random', 'heuristic', 'selfplay', or 'nn:<checkpoint_path>'."
            )
        opp_path = args.opponent[len("nn:") :]
        if not opp_path or not Path(opp_path).is_file():
            parser.error(
                f"--opponent checkpoint path does not exist: {opp_path!r}"
            )
    if args.episodes <= 0:
        parser.error("--episodes must be a positive integer.")
    if args.rollout_steps <= 0:
        parser.error("--rollout-steps must be a positive integer.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer.")
    if args.entropy_coef < 0.0:
        parser.error("--entropy-coef must be >= 0.0.")
    if args.entropy_end is not None and args.entropy_end < 0.0:
        parser.error("--entropy-end must be >= 0.0.")
    if not (0.0 <= args.gamma <= 1.0):
        parser.error("--gamma must be between 0.0 and 1.0.")
    if not (0.0 <= args.gae_lambda <= 1.0):
        parser.error("--gae-lambda must be between 0.0 and 1.0.")
    if args.value_clip_eps < 0.0:
        parser.error("--value-clip-eps must be >= 0.0.")
    if args.kl_ref_coef < 0.0:
        parser.error("--kl-ref-coef must be >= 0.0.")
    if args.kl_ref_end is not None and args.kl_ref_end < 0.0:
        parser.error("--kl-ref-end must be >= 0.0.")
    if args.target_kl < 0.0:
        parser.error("--target-kl must be >= 0.0.")
    if args.aux_loss_coef < 0.0:
        parser.error("--aux-loss-coef must be >= 0.0.")
    if args.epochs <= 0:
        parser.error("--epochs must be a positive integer.")
    if args.save_every < 0:
        parser.error("--save-every must be a non-negative integer.")
    if args.max_concurrent < 1:
        parser.error("--max-concurrent must be >= 1.")
    if args.lr <= 0:
        parser.error("--lr must be > 0.")
    if args.min_lr < 0 or args.min_lr > args.lr:
        parser.error("--min-lr must be >= 0 and <= --lr.")
    if not (0.0 <= args.anchor_prob <= 1.0):
        parser.error("--anchor-prob must be between 0.0 and 1.0.")
    if args.selfplay_chunk < 1:
        parser.error("--selfplay-chunk must be >= 1.")
    if args.snapshot_every < 1:
        parser.error("--snapshot-every must be >= 1.")
    if args.pool_size < 1:
        parser.error("--pool-size must be >= 1.")
    if not (0.0 <= args.latest_prob <= 1.0):
        parser.error("--latest-prob must be between 0.0 and 1.0.")
    if args.n_heads < 1:
        parser.error("--n-heads must be >= 1.")
    if args.n_layers < 1:
        parser.error("--n-layers must be >= 1.")
    if args.pbrs_start < 0.0:
        parser.error("--pbrs-start must be >= 0.0.")
    if args.pbrs_end < 0.0:
        parser.error("--pbrs-end must be >= 0.0.")
    if args.pfsp_power < 0.0:
        parser.error("--pfsp-power must be >= 0.0.")
    try:
        parse_showdown_ports(args.showdown_ports)
    except ValueError as exc:
        parser.error(str(exc))
    _parse_hidden_sizes(args.hidden_sizes)
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    load_dotenv()
    args = parse_args(argv)
    ports = _resolve_ports(args)
    if len(ports) > 1:
        _run_parallel_training(args, ports)
    else:
        asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
