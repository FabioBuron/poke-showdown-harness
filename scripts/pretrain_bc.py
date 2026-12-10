"""Behavioral Cloning (BC) pretraining script for SlotActorCriticNet."""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing as mp
import os
import random
import time
import traceback
import uuid
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection, wait
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle, Move, Pokemon
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import (
    EnsemblePolicyNet,
    EntityTransformerNet,
    PolicyNet,
    SlotActorCriticNet,
    atomic_backup_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE, action_index_to_order, get_action_mask
from poke_harness.core.features import (
    FEATURE_DIM,
    PRIV_DIM,
    encode_battle_state,
    encode_battle_state_for_dim,
    encode_privileged_opponent_team,
)
from poke_harness.core.state import BattleState, cleanup_battle_history, extract_battle_state
from poke_harness.training.parallel_rollout import parse_showdown_ports
from poke_harness.training.ppo import resolve_device

DEFAULT_BATTLE_FORMAT = "gen1randombattle"


def _is_force_switch(battle: AbstractBattle) -> bool:
    raw = battle.force_switch
    return any(raw) if isinstance(raw, list) else bool(raw)


def order_to_action_index(battle: AbstractBattle, order: BattleOrder) -> int | None:
    """Map a poke-env ``BattleOrder`` to the canonical ``0..8`` action index."""
    target = getattr(order, "order", None)
    if target is None:
        return None

    if isinstance(target, Move):
        if _is_force_switch(battle):
            return None
        available_moves = battle.available_moves[:4]
        for idx, move in enumerate(available_moves):
            if move is target:
                return idx
        for idx, move in enumerate(available_moves):
            if move.id == target.id:
                return idx
        return None

    if isinstance(target, Pokemon):
        available_switches = battle.available_switches[:5]
        for idx, pokemon in enumerate(available_switches):
            if pokemon is target:
                return 4 + idx
        for idx, pokemon in enumerate(available_switches):
            if pokemon.species == target.species:
                return 4 + idx
        return None

    return None


def compute_masked_bc_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked cross-entropy loss with legal-action-only label smoothing and entropy.

    Illegal actions receive exact ``0.0`` target probability and gradient via ``torch.where``.
    """
    bool_masks = masks.to(device=logits.device, dtype=torch.bool)
    masked_logits = logits.masked_fill(~bool_masks, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs)

    legal_counts = bool_masks.sum(dim=-1, keepdim=True).to(dtype=logits.dtype)
    eps = float(label_smoothing)
    other_prob = torch.where(
        legal_counts > 1.0,
        eps / torch.clamp(legal_counts - 1.0, min=1.0),
        torch.zeros_like(legal_counts),
    )
    target_probs = torch.where(bool_masks, other_prob, torch.zeros_like(log_probs))

    target_onehot = F.one_hot(targets.to(dtype=torch.long), num_classes=logits.shape[-1]).to(
        dtype=logits.dtype
    )
    target_val = torch.where(
        legal_counts > 1.0,
        torch.full_like(legal_counts, 1.0 - eps),
        torch.ones_like(legal_counts),
    )
    target_probs = torch.where(target_onehot > 0.5, target_val, target_probs)
    target_probs = torch.where(bool_masks, target_probs, torch.zeros_like(target_probs))

    per_sample_loss = -torch.where(
        bool_masks, target_probs * log_probs, torch.zeros_like(log_probs)
    ).sum(dim=-1)
    policy_loss = per_sample_loss.mean()

    per_sample_entropy = -torch.where(
        bool_masks, probs * log_probs, torch.zeros_like(log_probs)
    ).sum(dim=-1)
    entropy = per_sample_entropy.mean()
    return policy_loss, entropy


def compute_masked_kl_distill_loss(
    student_logits: torch.Tensor,
    masks: torch.Tensor,
    teacher_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked KL-distillation cross-entropy, KL divergence, and student entropy.

    Illegal actions receive exact ``0.0`` target probability and gradient via ``torch.where``.
    """
    bool_masks = masks.to(device=student_logits.device, dtype=torch.bool)
    masked_logits = student_logits.masked_fill(~bool_masks, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    student_probs = torch.exp(log_probs)

    safe_t_probs = torch.where(
        bool_masks,
        teacher_probs.to(device=student_logits.device, dtype=student_logits.dtype),
        torch.zeros_like(log_probs),
    )
    safe_t_probs = safe_t_probs / safe_t_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    ce_per_sample = -torch.where(
        bool_masks, safe_t_probs * log_probs, torch.zeros_like(log_probs)
    ).sum(dim=-1)
    ce_loss = ce_per_sample.mean()

    positive_t = bool_masks & (safe_t_probs > 0.0)
    t_log_probs = torch.where(
        positive_t,
        torch.log(safe_t_probs.clamp(min=1e-12)),
        torch.zeros_like(log_probs),
    )
    kl_per_sample = torch.where(
        positive_t,
        safe_t_probs * (t_log_probs - log_probs),
        torch.zeros_like(log_probs),
    ).sum(dim=-1)
    kl_div = kl_per_sample.mean().clamp(min=0.0)

    ent_per_sample = -torch.where(
        bool_masks, student_probs * log_probs, torch.zeros_like(log_probs)
    ).sum(dim=-1)
    student_entropy = ent_per_sample.mean()
    return ce_loss, kl_div, student_entropy


def parse_teacher_spec(raw: str) -> tuple[str, list[str]]:
    """Parse ``--teacher`` specification into ``('heuristic', [])`` or ``('nn', [paths...])``."""
    spec = raw.strip()
    if spec == "heuristic":
        return ("heuristic", [])
    parts = [part.strip() for part in spec.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(
            "--teacher must be 'heuristic' or comma-separated 'nn:<checkpoint_path>' entries."
        )
    paths: list[str] = []
    for part in parts:
        if not part.startswith("nn:") or len(part) <= 3:
            raise ValueError(
                "--teacher must be 'heuristic' or comma-separated 'nn:<checkpoint_path>' entries."
            )
        ckpt_path = part[3:].strip()
        if not ckpt_path:
            raise ValueError(
                "--teacher must be 'heuristic' or comma-separated 'nn:<checkpoint_path>' entries."
            )
        paths.append(ckpt_path)
    return ("nn", paths)


def compute_ensemble_teacher_probs(
    teachers: Sequence[PolicyNet],
    state: BattleState,
    mask: np.ndarray,
    *,
    distill_temp: float,
    device: str | torch.device,
) -> tuple[int, np.ndarray]:
    """Compute ensemble-averaged legal action probabilities across heterogeneous NN teachers."""
    if not teachers:
        raise ValueError("teachers must not be empty.")
    if distill_temp <= 0.0:
        raise ValueError(f"distill_temp must be > 0.0, got {distill_temp}")
    mask_arr = np.asarray(mask, dtype=bool)
    if not mask_arr.any():
        raise ValueError("Action mask must have at least one legal action.")

    dev = torch.device(device)
    mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=dev).unsqueeze(0)
    probs_list: list[torch.Tensor] = []

    with torch.inference_mode():
        for teacher in teachers:
            teacher.eval()
            if isinstance(teacher, EnsemblePolicyNet):
                probs_k = teacher.select_probs_from_state(
                    state,
                    mask_t,
                    temperature=float(distill_temp),
                ).to(device=dev, dtype=torch.float32)
            else:
                t_obs = encode_battle_state_for_dim(state, teacher.feature_dim)
                t_obs_t = torch.as_tensor(t_obs, dtype=torch.float32, device=dev).unsqueeze(0)
                t_logits, _ = teacher(t_obs_t)
                masked_logits = t_logits.masked_fill(~mask_t, -1e9)
                probs_k = F.softmax(masked_logits / float(distill_temp), dim=-1)
                probs_k = torch.where(mask_t, probs_k, torch.zeros_like(probs_k))
            probs_list.append(probs_k)

        ensemble_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        ensemble_probs = torch.where(
            mask_t, ensemble_probs, torch.zeros_like(ensemble_probs)
        )
        legal_sum = ensemble_probs.sum(dim=-1, keepdim=True)
        ensemble_probs = torch.where(
            legal_sum > 0.0,
            ensemble_probs / legal_sum.clamp(min=1e-12),
            torch.zeros_like(ensemble_probs),
        )
        action_idx = int(
            ensemble_probs.masked_fill(~mask_t, -1.0).argmax(dim=-1).item()
        )
        probs_np = (
            ensemble_probs.squeeze(0).detach().cpu().numpy().astype(np.float32)
        )
    return action_idx, probs_np


class BCCollectorPlayer(SimpleHeuristicsPlayer):
    """SimpleHeuristicsPlayer that records legal decision trajectories per battle."""

    def __init__(self, gamma: float = 0.99, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gamma = float(gamma)
        self._opponent: Player | None = None
        self._active_episodes: dict[
            str, list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]
        ] = {}
        self.completed_episodes: list[
            list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]
        ] = []

    def set_opponent(self, opponent: Player | None) -> None:
        """Store opponent reference for privileged team encoding."""
        self._opponent = opponent

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        order = super().choose_move(battle)
        if battle.active_pokemon is not None and battle.opponent_active_pokemon is not None:
            mask = np.asarray(get_action_mask(battle), dtype=bool)
            action_idx = order_to_action_index(battle, order)
            if mask.sum() > 1 and action_idx is not None and mask[action_idx]:
                state = extract_battle_state(battle)
                obs = encode_battle_state(state)
                opp_battle = (
                    self._opponent.battles.get(battle.battle_tag)
                    if self._opponent is not None
                    else None
                )
                priv_obs = encode_privileged_opponent_team(battle, opp_battle)
                self._active_episodes.setdefault(battle.battle_tag, []).append(
                    (obs, priv_obs, mask, int(action_idx))
                )
        return order

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        steps = self._active_episodes.pop(battle.battle_tag, [])
        if steps and battle.won is not None:
            terminal_val = 1.0 if battle.won else -1.0
            total_steps = len(steps)
            episode = [
                (
                    obs,
                    priv_obs,
                    mask,
                    action_idx,
                    float(terminal_val * (self.gamma ** (total_steps - 1 - turn_step))),
                )
                for turn_step, (obs, priv_obs, mask, action_idx) in enumerate(steps)
            ]
            self.completed_episodes.append(episode)
        cleanup_battle_history(getattr(battle, "battle_tag", None))
        super()._battle_finished_callback(battle)


class NNDistillCollectorPlayer(Player):
    """Frozen NN teacher (single or ensemble) player recording soft distributions for KL distillation."""

    def __init__(
        self,
        teacher: PolicyNet | Sequence[PolicyNet] | None = None,
        *,
        teachers: PolicyNet | Sequence[PolicyNet] | None = None,
        distill_temp: float = 1.15,
        gamma: float = 0.99,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        raw_teachers = teachers if teachers is not None else teacher
        if raw_teachers is None:
            raise ValueError("Provide teacher or teachers.")
        if isinstance(raw_teachers, Sequence) and not isinstance(
            raw_teachers, (str, bytes)
        ):
            self.teachers: list[PolicyNet] = list(raw_teachers)
        else:
            self.teachers = [raw_teachers]
        if not self.teachers:
            raise ValueError("teachers must not be empty.")
        self.teacher: PolicyNet = self.teachers[0]
        self.distill_temp = float(distill_temp)
        self.gamma = float(gamma)
        self.device = torch.device(device)
        self._opponent: Player | None = None
        self._active_episodes: dict[
            str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = {}
        self.completed_episodes: list[
            list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]
        ] = []
        super().__init__(**kwargs)

    def set_opponent(self, opponent: Player | None) -> None:
        """Store opponent reference for privileged team encoding."""
        self._opponent = opponent

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        mask = np.asarray(get_action_mask(battle), dtype=bool)
        if not mask.any():
            return self.choose_random_move(battle)

        state = extract_battle_state(battle)
        action_idx, t_probs = compute_ensemble_teacher_probs(
            self.teachers,
            state,
            mask,
            distill_temp=self.distill_temp,
            device=self.device,
        )

        if (
            battle.active_pokemon is not None
            and battle.opponent_active_pokemon is not None
            and mask.sum() > 1
        ):
            obs_student = encode_battle_state(state)
            opp_battle = (
                self._opponent.battles.get(battle.battle_tag)
                if self._opponent is not None
                else None
            )
            priv_obs = encode_privileged_opponent_team(battle, opp_battle)
            self._active_episodes.setdefault(battle.battle_tag, []).append(
                (obs_student, priv_obs, mask, t_probs)
            )

        return action_index_to_order(battle, action_idx)

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        steps = self._active_episodes.pop(battle.battle_tag, [])
        if steps and battle.won is not None:
            terminal_val = 1.0 if battle.won else -1.0
            total_steps = len(steps)
            episode = [
                (
                    obs,
                    priv_obs,
                    mask,
                    t_probs,
                    float(terminal_val * (self.gamma ** (total_steps - 1 - turn_step))),
                )
                for turn_step, (obs, priv_obs, mask, t_probs) in enumerate(steps)
            ]
            self.completed_episodes.append(episode)
        cleanup_battle_history(getattr(battle, "battle_tag", None))
        super()._battle_finished_callback(battle)


def _episodes_to_tensors(
    episodes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]]],
    *,
    is_distill: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_list: list[np.ndarray] = []
    priv_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    target_list: list[Any] = []
    ret_list: list[float] = []
    for ep in episodes:
        for obs, priv_obs, mask, target, ret in ep:
            obs_list.append(obs)
            priv_list.append(priv_obs)
            mask_list.append(mask)
            target_list.append(target)
            ret_list.append(ret)
    target_tensor = (
        torch.as_tensor(np.stack(target_list), dtype=torch.float32)
        if is_distill
        else torch.as_tensor(target_list, dtype=torch.int64)
    )
    return (
        torch.as_tensor(np.stack(obs_list), dtype=torch.float32),
        torch.as_tensor(np.stack(priv_list), dtype=torch.float32),
        torch.as_tensor(np.stack(mask_list), dtype=torch.bool),
        target_tensor,
        torch.as_tensor(ret_list, dtype=torch.float32),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    load_dotenv()
    default_port = int(os.environ.get("SHOWDOWN_PORT", "8001"))
    parser = argparse.ArgumentParser(
        description="Pretrain SlotActorCriticNet or EntityTransformerNet via BC or KL distillation."
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--arch", type=str, choices=("slot", "transformer"), default="slot")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="models/nn_slot_v2_bc.pt")
    parser.add_argument(
        "--backup-dir",
        type=str,
        default=None,
        help="Optional directory for atomic checkpoint backups on each best save.",
    )
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument(
        "--showdown-ports",
        type=str,
        default="8001",
        help="Comma-separated Pokémon Showdown ports for multi-shard collection (default: '8001').",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default="heuristic",
        help=(
            "Teacher source: 'heuristic' or comma-separated "
            "'nn:<checkpoint_path>,...' (default: 'heuristic')."
        ),
    )
    parser.add_argument(
        "--distill-temp",
        type=float,
        default=1.15,
        help="Softmax temperature for NN teacher distillation (default: 1.15).",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        default=False,
        help="Enable asymmetric privileged Critic on EntityTransformerNet student.",
    )
    parser.add_argument(
        "--attn-pool",
        action="store_true",
        default=False,
        help="Enable masked attention pooling on EntityTransformerNet student.",
    )
    parser.add_argument(
        "--swiglu",
        action="store_true",
        default=False,
        help="Enable SwiGLU Transformer blocks on EntityTransformerNet student.",
    )
    parser.add_argument(
        "--aux-heads",
        action="store_true",
        default=False,
        help="Enable auxiliary opponent-modeling heads on EntityTransformerNet student.",
    )
    parser.add_argument(
        "--heuristic-mix",
        type=float,
        default=0.25,
        help="Fraction of NN teacher episodes played against SimpleHeuristicsPlayer (default: 0.25).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device ('auto', 'cpu', or 'cuda', default: 'auto').",
    )
    args = parser.parse_args(argv)
    try:
        parse_teacher_spec(args.teacher)
    except ValueError as exc:
        parser.error(str(exc))
    if args.distill_temp <= 0.0:
        parser.error("--distill-temp must be > 0.0.")
    if not (0.0 <= args.heuristic_mix <= 1.0):
        parser.error("--heuristic-mix must be between 0.0 and 1.0.")
    try:
        parse_showdown_ports(args.showdown_ports)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _resolve_ports(args: argparse.Namespace) -> list[int]:
    raw_ports = getattr(args, "showdown_ports", "8001")
    if raw_ports != "8001" or int(args.port) == 8001:
        return parse_showdown_ports(raw_ports)
    return parse_showdown_ports(str(args.port))


async def _collect_episodes(
    args: argparse.Namespace,
    *,
    device: str = "cpu",
    host: str = "localhost",
) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]]]:
    server_config = ServerConfiguration(
        websocket_url=f"ws://{host}:{args.port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
    teacher_kind, teacher_paths = parse_teacher_spec(args.teacher)
    if teacher_kind == "heuristic":
        acc1 = AccountConfiguration(f"bc1_{uuid.uuid4().hex[:8]}", None)
        acc2 = AccountConfiguration(f"bc2_{uuid.uuid4().hex[:8]}", None)

        player1 = BCCollectorPlayer(
            gamma=args.gamma,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc1,
            max_concurrent_battles=args.max_concurrent,
        )
        player2 = BCCollectorPlayer(
            gamma=args.gamma,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc2,
            max_concurrent_battles=args.max_concurrent,
        )
        player1.set_opponent(player2)
        player2.set_opponent(player1)
        await player1.battle_against(player2, n_battles=args.episodes)
        return player1.completed_episodes + player2.completed_episodes

    teacher_models: list[PolicyNet] = []
    for ckpt_path in teacher_paths:
        teacher_model = load_checkpoint(ckpt_path, device=device)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad_(False)
        teacher_models.append(teacher_model)

    n_heur = int(round(args.episodes * args.heuristic_mix))
    n_self = args.episodes - n_heur
    episodes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]]] = []

    if n_heur > 0:
        acc_t = AccountConfiguration(f"dtH_{uuid.uuid4().hex[:8]}", None)
        acc_h = AccountConfiguration(f"dhO_{uuid.uuid4().hex[:8]}", None)
        heur_teacher = NNDistillCollectorPlayer(
            teachers=teacher_models,
            distill_temp=args.distill_temp,
            gamma=args.gamma,
            device=device,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc_t,
            max_concurrent_battles=args.max_concurrent,
        )
        heur_opp = SimpleHeuristicsPlayer(
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc_h,
            max_concurrent_battles=args.max_concurrent,
        )
        heur_teacher.set_opponent(heur_opp)
        await heur_teacher.battle_against(heur_opp, n_battles=n_heur)
        episodes.extend(heur_teacher.completed_episodes)

    if n_self > 0:
        acc_s1 = AccountConfiguration(f"dt1_{uuid.uuid4().hex[:8]}", None)
        acc_s2 = AccountConfiguration(f"dt2_{uuid.uuid4().hex[:8]}", None)
        self_p1 = NNDistillCollectorPlayer(
            teachers=teacher_models,
            distill_temp=args.distill_temp,
            gamma=args.gamma,
            device=device,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc_s1,
            max_concurrent_battles=args.max_concurrent,
        )
        self_p2 = NNDistillCollectorPlayer(
            teachers=teacher_models,
            distill_temp=args.distill_temp,
            gamma=args.gamma,
            device=device,
            battle_format=DEFAULT_BATTLE_FORMAT,
            server_configuration=server_config,
            account_configuration=acc_s2,
            max_concurrent_battles=args.max_concurrent,
        )
        self_p1.set_opponent(self_p2)
        self_p2.set_opponent(self_p1)
        await self_p1.battle_against(self_p2, n_battles=n_self)
        episodes.extend(self_p1.completed_episodes + self_p2.completed_episodes)

    return episodes


def _configure_worker_cpu_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _pack_episodes_payload(
    episodes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]]],
    *,
    is_distill: bool,
) -> dict[str, np.ndarray]:
    """Pack collected episodes into compact NumPy arrays for IPC transport."""
    obs_list: list[np.ndarray] = []
    priv_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    target_list: list[int] = []
    teacher_probs_list: list[np.ndarray] = []
    ret_list: list[float] = []
    ep_lengths: list[int] = []

    for ep in episodes:
        if not ep:
            continue
        ep_lengths.append(len(ep))
        for obs, priv_obs, mask, target, ret in ep:
            obs_list.append(obs)
            priv_list.append(priv_obs)
            mask_list.append(mask)
            if is_distill:
                probs = np.asarray(target, dtype=np.float32)
                teacher_probs_list.append(probs)
                target_list.append(int(np.argmax(probs)))
            else:
                target_list.append(int(target))
            ret_list.append(float(ret))

    if not obs_list:
        return {
            "obs": np.empty((0, FEATURE_DIM), dtype=np.float32),
            "priv_obs": np.empty((0, PRIV_DIM), dtype=np.float32),
            "masks": np.empty((0, ACTION_SPACE_SIZE), dtype=bool),
            "targets": np.empty((0,), dtype=np.int64),
            "teacher_probs": np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32),
            "returns": np.empty((0,), dtype=np.float32),
            "episode_lengths": np.empty((0,), dtype=np.int64),
        }

    return {
        "obs": np.stack(obs_list).astype(np.float32, copy=False),
        "priv_obs": np.stack(priv_list).astype(np.float32, copy=False),
        "masks": np.stack(mask_list).astype(bool, copy=False),
        "targets": np.asarray(target_list, dtype=np.int64),
        "teacher_probs": (
            np.stack(teacher_probs_list).astype(np.float32, copy=False)
            if is_distill
            else np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32)
        ),
        "returns": np.asarray(ret_list, dtype=np.float32),
        "episode_lengths": np.asarray(ep_lengths, dtype=np.int64),
    }


def aggregate_shard_payloads(
    payloads: Sequence[dict[str, np.ndarray]],
    *,
    is_distill: bool,
) -> dict[str, np.ndarray]:
    """Concatenate per-shard NumPy payloads into a single training dataset."""
    non_empty = [p for p in payloads if int(p["obs"].shape[0]) > 0]
    if not non_empty:
        return {
            "obs": np.empty((0, FEATURE_DIM), dtype=np.float32),
            "priv_obs": np.empty((0, PRIV_DIM), dtype=np.float32),
            "masks": np.empty((0, ACTION_SPACE_SIZE), dtype=bool),
            "targets": np.empty((0,), dtype=np.int64),
            "teacher_probs": np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32),
            "returns": np.empty((0,), dtype=np.float32),
            "episode_lengths": np.empty((0,), dtype=np.int64),
        }

    obs = np.concatenate([p["obs"] for p in non_empty], axis=0).astype(np.float32, copy=False)
    priv_obs = np.concatenate([p["priv_obs"] for p in non_empty], axis=0).astype(
        np.float32, copy=False
    )
    masks = np.concatenate([p["masks"] for p in non_empty], axis=0).astype(bool, copy=False)
    targets = np.concatenate([p["targets"] for p in non_empty], axis=0).astype(
        np.int64, copy=False
    )
    returns = np.concatenate([p["returns"] for p in non_empty], axis=0).astype(
        np.float32, copy=False
    )
    if is_distill:
        teacher_probs = np.concatenate([p["teacher_probs"] for p in non_empty], axis=0).astype(
            np.float32, copy=False
        )
    else:
        teacher_probs = np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32)

    out: dict[str, np.ndarray] = {
        "obs": obs,
        "priv_obs": priv_obs,
        "masks": masks,
        "targets": targets,
        "teacher_probs": teacher_probs,
        "returns": returns,
    }
    if all("episode_lengths" in p for p in non_empty):
        out["episode_lengths"] = np.concatenate(
            [p["episode_lengths"] for p in non_empty], axis=0
        ).astype(np.int64, copy=False)
    return out


def _split_payload_train_val(
    payload: dict[str, np.ndarray],
    *,
    val_split: float,
    seed: int,
    is_distill: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    int,
    int,
]:
    obs = payload["obs"]
    priv_obs = payload["priv_obs"]
    masks = payload["masks"]
    raw_targets = payload["teacher_probs"] if is_distill else payload["targets"]
    returns = payload["returns"]
    n_total = int(obs.shape[0])

    rng = np.random.default_rng(seed)
    ep_lengths = payload.get("episode_lengths")
    if (
        ep_lengths is not None
        and len(ep_lengths) >= 2
        and int(ep_lengths.sum()) == n_total
    ):
        n_eps = len(ep_lengths)
        perm = rng.permutation(n_eps)
        val_count = max(1, int(round(n_eps * val_split)))
        val_count = min(val_count, n_eps - 1)
        val_ep_set = set(perm[:val_count].tolist())

        train_slices: list[slice] = []
        val_slices: list[slice] = []
        cursor = 0
        for ep_idx, length in enumerate(ep_lengths.tolist()):
            s = slice(cursor, cursor + int(length))
            cursor += int(length)
            if ep_idx in val_ep_set:
                val_slices.append(s)
            else:
                train_slices.append(s)
        train_idx = np.concatenate([np.arange(s.start, s.stop) for s in train_slices])
        val_idx = np.concatenate([np.arange(s.start, s.stop) for s in val_slices])
        n_train_eps = n_eps - val_count
        n_val_eps = val_count
    else:
        if n_total < 2:
            raise RuntimeError("Insufficient BC transitions collected for train/val split.")
        perm = rng.permutation(n_total)
        val_count = max(1, int(round(n_total * val_split)))
        val_count = min(val_count, n_total - 1)
        val_idx = perm[:val_count]
        train_idx = perm[val_count:]
        n_train_eps = int(len(train_idx))
        n_val_eps = int(len(val_idx))

    target_dtype = torch.float32 if is_distill else torch.int64
    train_tensors = (
        torch.as_tensor(obs[train_idx], dtype=torch.float32),
        torch.as_tensor(priv_obs[train_idx], dtype=torch.float32),
        torch.as_tensor(masks[train_idx], dtype=torch.bool),
        torch.as_tensor(raw_targets[train_idx], dtype=target_dtype),
        torch.as_tensor(returns[train_idx], dtype=torch.float32),
    )
    val_tensors = (
        torch.as_tensor(obs[val_idx], dtype=torch.float32),
        torch.as_tensor(priv_obs[val_idx], dtype=torch.float32),
        torch.as_tensor(masks[val_idx], dtype=torch.bool),
        torch.as_tensor(raw_targets[val_idx], dtype=target_dtype),
        torch.as_tensor(returns[val_idx], dtype=torch.float32),
    )
    return train_tensors, val_tensors, n_train_eps, n_val_eps


def bc_collect_worker(
    worker_id: int,
    port: int,
    res_conn: Connection,
    config: dict[str, Any],
) -> None:
    """CPU worker process collecting BC/distill episodes against one Showdown shard."""
    del worker_id
    _configure_worker_cpu_threads()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        worker_args = argparse.Namespace(**config)
        worker_args.port = int(port)
        episodes = loop.run_until_complete(
            _collect_episodes(worker_args, device="cpu", host="127.0.0.1")
        )
        is_distill = worker_args.teacher != "heuristic"
        payload = _pack_episodes_payload(episodes, is_distill=is_distill)
        res_conn.send(("ok", payload))
    except BaseException:
        try:
            res_conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            loop.close()
        except Exception:
            pass


def collect_episodes_multi_shard(
    args: argparse.Namespace,
    ports: list[int],
    *,
    worker_target: Callable[..., None] | None = None,
) -> dict[str, np.ndarray]:
    """Collect BC/distillation trajectories in parallel across ``len(ports)`` CPU workers."""
    if not ports:
        raise ValueError("ports must not be empty.")
    target = worker_target or bc_collect_worker
    k = len(ports)
    base_eps, rem = divmod(int(args.episodes), k)
    shard_counts = [base_eps + (1 if idx < rem else 0) for idx in range(k)]

    ctx = mp.get_context("spawn")
    workers: list[tuple[int, int, Any, Connection]] = []
    payloads: list[dict[str, np.ndarray]] = []
    is_distill = args.teacher != "heuristic"

    try:
        for worker_id, (port, n_eps) in enumerate(zip(ports, shard_counts, strict=True)):
            if n_eps <= 0:
                continue
            parent_res, child_res = ctx.Pipe(duplex=False)
            worker_cfg = {
                "episodes": n_eps,
                "max_concurrent": args.max_concurrent,
                "gamma": args.gamma,
                "port": port,
                "teacher": args.teacher,
                "distill_temp": args.distill_temp,
                "heuristic_mix": args.heuristic_mix,
                "seed": int(args.seed) + worker_id,
            }
            proc = ctx.Process(
                target=target,
                args=(worker_id, port, child_res, worker_cfg),
                daemon=True,
            )
            proc.start()
            child_res.close()
            workers.append((worker_id, port, proc, parent_res))

        pending = {conn: (wid, port, proc) for wid, port, proc, conn in workers}
        while pending:
            ready = wait(list(pending.keys()), timeout=1.0)
            if not ready:
                for wid, port, proc in pending.values():
                    if not proc.is_alive():
                        raise RuntimeError(
                            f"BC worker {wid} (port {port}) exited unexpectedly "
                            f"(exitcode={proc.exitcode})."
                        )
                continue
            for conn in ready:
                wid, port, _ = pending.pop(conn)
                msg_type, msg_val = conn.recv()
                if msg_type == "error":
                    raise RuntimeError(
                        f"BC worker {wid} (port {port}) failed:\n{msg_val}"
                    )
                if msg_type != "ok":
                    raise RuntimeError(
                        f"Unexpected BC worker message {msg_type!r} from worker {wid}"
                    )
                payloads.append(msg_val)
    finally:
        for _, _, proc, conn in workers:
            if proc.is_alive():
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            try:
                conn.close()
            except Exception:
                pass

    return aggregate_shard_payloads(payloads, is_distill=is_distill)


def _evaluate(
    model: PolicyNet,
    obs: torch.Tensor,
    priv_obs: torch.Tensor,
    masks: torch.Tensor,
    targets: torch.Tensor,
    returns: torch.Tensor,
    batch_size: int,
    label_smoothing: float,
    *,
    is_distill: bool,
    device: str,
) -> dict[str, float]:
    model.eval()
    n = obs.shape[0]
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    kl_sum = 0.0
    value_loss_sum = 0.0
    entropy_sum = 0.0
    correct = 0
    use_priv = isinstance(model, EntityTransformerNet) and model.use_privileged_critic

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_obs = obs[start:end].to(device)
            b_priv = priv_obs[start:end].to(device) if use_priv else None
            b_masks = masks[start:end].to(device)
            b_targets = targets[start:end].to(device)
            b_returns = returns[start:end].to(device)
            bs = end - start

            logits, values = model(b_obs, privileged_x=b_priv)
            if is_distill:
                policy_loss, kl_div, entropy = compute_masked_kl_distill_loss(
                    logits, b_masks, b_targets
                )
                target_actions = b_targets.argmax(dim=-1)
            else:
                policy_loss, entropy = compute_masked_bc_loss(
                    logits, b_masks, b_targets, label_smoothing
                )
                kl_div = torch.zeros((), device=logits.device, dtype=logits.dtype)
                target_actions = b_targets

            if is_distill:
                value_loss = F.huber_loss(values, b_returns, delta=0.5)
                loss = policy_loss + 0.25 * value_loss
            else:
                value_loss = F.mse_loss(values, b_returns)
                loss = policy_loss + 0.5 * value_loss

            masked_logits = logits.masked_fill(~b_masks, -1e9)
            preds = masked_logits.argmax(dim=-1)
            correct += int((preds == target_actions).sum().item())

            total_loss_sum += float(loss.item()) * bs
            policy_loss_sum += float(policy_loss.item()) * bs
            kl_sum += float(kl_div.item()) * bs
            value_loss_sum += float(value_loss.item()) * bs
            entropy_sum += float(entropy.item()) * bs

    return {
        "val_loss": total_loss_sum / n,
        "val_policy_loss": policy_loss_sum / n,
        "val_kl": kl_sum / n,
        "val_value_loss": value_loss_sum / n,
        "val_entropy": entropy_sum / n,
        "val_top1_acc": correct / n,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    print(f"Using device: {device}", flush=True)
    is_distill = args.teacher != "heuristic"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ports = _resolve_ports(args)
    t0 = time.monotonic()
    if len(ports) == 1:
        args.port = ports[0]
        print(
            f"Collecting {args.episodes} battles (teacher={args.teacher}, "
            f"max_concurrent={args.max_concurrent}, port={args.port})...",
            flush=True,
        )
        episodes = asyncio.run(_collect_episodes(args, device=device))
        collect_elapsed = time.monotonic() - t0
        total_transitions = sum(len(ep) for ep in episodes)
        print(
            f"Collected {len(episodes)} trajectories / {total_transitions} decision transitions "
            f"in {collect_elapsed:.1f}s.",
            flush=True,
        )
        if len(episodes) < 2 or total_transitions == 0:
            raise RuntimeError("Insufficient BC data collected.")

        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(episodes))
        val_count = max(1, int(round(len(episodes) * args.val_split)))
        val_count = min(val_count, len(episodes) - 1)
        val_idx = set(perm[:val_count].tolist())
        train_eps = [episodes[i] for i in range(len(episodes)) if i not in val_idx]
        val_eps = [episodes[i] for i in range(len(episodes)) if i in val_idx]

        train_obs, train_priv, train_masks, train_targets, train_returns = (
            _episodes_to_tensors(train_eps, is_distill=is_distill)
        )
        val_obs, val_priv, val_masks, val_targets, val_returns = _episodes_to_tensors(
            val_eps, is_distill=is_distill
        )
        print(
            f"Split: train={len(train_eps)} episodes ({train_obs.shape[0]} transitions), "
            f"val={len(val_eps)} episodes ({val_obs.shape[0]} transitions)",
            flush=True,
        )
    else:
        print(
            f"Collecting {args.episodes} battles across {len(ports)} shards "
            f"(teacher={args.teacher}, max_concurrent={args.max_concurrent}, ports={ports})...",
            flush=True,
        )
        payload = collect_episodes_multi_shard(args, ports)
        collect_elapsed = time.monotonic() - t0
        total_transitions = int(payload["obs"].shape[0])
        n_eps = int(payload["episode_lengths"].shape[0]) if "episode_lengths" in payload else 0
        print(
            f"Collected {n_eps} trajectories / {total_transitions} decision transitions "
            f"in {collect_elapsed:.1f}s.",
            flush=True,
        )
        if total_transitions < 2:
            raise RuntimeError("Insufficient BC data collected.")
        (
            (train_obs, train_priv, train_masks, train_targets, train_returns),
            (val_obs, val_priv, val_masks, val_targets, val_returns),
            n_train_eps,
            n_val_eps,
        ) = _split_payload_train_val(
            payload,
            val_split=args.val_split,
            seed=args.seed,
            is_distill=is_distill,
        )
        print(
            f"Split: train={n_train_eps} episodes ({train_obs.shape[0]} transitions), "
            f"val={n_val_eps} episodes ({val_obs.shape[0]} transitions)",
            flush=True,
        )

    if args.arch == "transformer":
        model: PolicyNet = EntityTransformerNet(
            d_model=args.hidden_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            use_privileged_critic=args.privileged_critic,
            use_attn_pool=args.attn_pool,
            use_swiglu=args.swiglu,
            use_aux_heads=args.aux_heads,
        ).to(device)
    else:
        model = SlotActorCriticNet(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    best_val_score = float("inf")
    n_train = train_obs.shape[0]
    train_start = time.monotonic()
    use_priv = isinstance(model, EntityTransformerNet) and model.use_privileged_critic

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train)
        train_loss_sum = 0.0
        for start in range(0, n_train, args.batch_size):
            idx = order[start : start + args.batch_size]
            b_obs = train_obs[idx].to(device)
            b_priv = train_priv[idx].to(device) if use_priv else None
            b_masks = train_masks[idx].to(device)
            b_targets = train_targets[idx].to(device)
            b_returns = train_returns[idx].to(device)

            logits, values = model(b_obs, privileged_x=b_priv)
            if is_distill:
                policy_loss, _, _ = compute_masked_kl_distill_loss(
                    logits, b_masks, b_targets
                )
                value_loss = F.huber_loss(values, b_returns, delta=0.5)
                loss = policy_loss + 0.25 * value_loss
            else:
                policy_loss, _ = compute_masked_bc_loss(
                    logits, b_masks, b_targets, args.label_smoothing
                )
                value_loss = F.mse_loss(values, b_returns)
                loss = policy_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += float(loss.item()) * idx.shape[0]

        scheduler.step()
        train_loss = train_loss_sum / n_train
        val_metrics = _evaluate(
            model,
            val_obs,
            val_priv,
            val_masks,
            val_targets,
            val_returns,
            args.batch_size,
            args.label_smoothing,
            is_distill=is_distill,
            device=device,
        )
        elapsed = time.monotonic() - train_start
        improved = ""
        val_score = val_metrics["val_kl"] if is_distill else val_metrics["val_loss"]
        if args.epochs == 1 or val_score < best_val_score:
            best_val_score = val_score
            save_checkpoint(args.save_path, model)
            atomic_backup_checkpoint(args.save_path, args.backup_dir)
            improved = " [saved]"

        kl_str = f"val_kl={val_metrics['val_kl']:.4f} | " if is_distill else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_top1_acc={val_metrics['val_top1_acc']:.4f} | "
            f"{kl_str}"
            f"val_entropy={val_metrics['val_entropy']:.4f} | "
            f"val_value_loss={val_metrics['val_value_loss']:.4f} | "
            f"elapsed={elapsed:.1f}s{improved}",
            flush=True,
        )


if __name__ == "__main__":
    main()
