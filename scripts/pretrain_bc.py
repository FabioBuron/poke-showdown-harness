"""Behavioral Cloning (BC) pretraining script for SlotActorCriticNet."""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import time
import uuid
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle, Move, Pokemon
from poke_env.player import SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import (
    EntityTransformerNet,
    PolicyNet,
    SlotActorCriticNet,
    save_checkpoint,
)
from poke_harness.core.actions import get_action_mask
from poke_harness.core.features import encode_battle_state
from poke_harness.core.state import extract_battle_state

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


class BCCollectorPlayer(SimpleHeuristicsPlayer):
    """SimpleHeuristicsPlayer that records legal decision trajectories per battle."""

    def __init__(self, gamma: float = 0.99, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gamma = float(gamma)
        self._active_episodes: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {}
        self.completed_episodes: list[
            list[tuple[np.ndarray, np.ndarray, int, float]]
        ] = []

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        order = super().choose_move(battle)
        if battle.active_pokemon is not None and battle.opponent_active_pokemon is not None:
            mask = np.asarray(get_action_mask(battle), dtype=bool)
            action_idx = order_to_action_index(battle, order)
            if mask.sum() > 1 and action_idx is not None and mask[action_idx]:
                state = extract_battle_state(battle)
                obs = encode_battle_state(state)
                self._active_episodes.setdefault(battle.battle_tag, []).append(
                    (obs, mask, int(action_idx))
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
                    mask,
                    action_idx,
                    float(terminal_val * (self.gamma ** (total_steps - 1 - turn_step))),
                )
                for turn_step, (obs, mask, action_idx) in enumerate(steps)
            ]
            self.completed_episodes.append(episode)
        super()._battle_finished_callback(battle)


def _episodes_to_tensors(
    episodes: list[list[tuple[np.ndarray, np.ndarray, int, float]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []
    for ep in episodes:
        for obs, mask, act, ret in ep:
            obs_list.append(obs)
            mask_list.append(mask)
            act_list.append(act)
            ret_list.append(ret)
    return (
        torch.as_tensor(np.stack(obs_list), dtype=torch.float32),
        torch.as_tensor(np.stack(mask_list), dtype=torch.bool),
        torch.as_tensor(act_list, dtype=torch.int64),
        torch.as_tensor(ret_list, dtype=torch.float32),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    load_dotenv()
    default_port = int(os.environ.get("SHOWDOWN_PORT", "8001"))
    parser = argparse.ArgumentParser(
        description="Pretrain SlotActorCriticNet via Behavioral Cloning from SimpleHeuristicsPlayer."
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
    parser.add_argument("--port", type=int, default=default_port)
    return parser.parse_args(argv)


async def _collect_episodes(args: argparse.Namespace) -> list[
    list[tuple[np.ndarray, np.ndarray, int, float]]
]:
    server_config = ServerConfiguration(
        websocket_url=f"ws://localhost:{args.port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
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
    await player1.battle_against(player2, n_battles=args.episodes)
    return player1.completed_episodes + player2.completed_episodes


def _evaluate(
    model: PolicyNet,
    obs: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    returns: torch.Tensor,
    batch_size: int,
    label_smoothing: float,
) -> dict[str, float]:
    model.eval()
    n = obs.shape[0]
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    entropy_sum = 0.0
    correct = 0

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_obs = obs[start:end]
            b_masks = masks[start:end]
            b_actions = actions[start:end]
            b_returns = returns[start:end]
            bs = end - start

            logits, values = model(b_obs)
            policy_loss, entropy = compute_masked_bc_loss(
                logits, b_masks, b_actions, label_smoothing
            )
            value_loss = F.mse_loss(values, b_returns)
            loss = policy_loss + 0.5 * value_loss

            masked_logits = logits.masked_fill(~b_masks, -1e9)
            preds = masked_logits.argmax(dim=-1)
            correct += int((preds == b_actions).sum().item())

            total_loss_sum += float(loss.item()) * bs
            policy_loss_sum += float(policy_loss.item()) * bs
            value_loss_sum += float(value_loss.item()) * bs
            entropy_sum += float(entropy.item()) * bs

    return {
        "val_loss": total_loss_sum / n,
        "val_policy_loss": policy_loss_sum / n,
        "val_value_loss": value_loss_sum / n,
        "val_entropy": entropy_sum / n,
        "val_top1_acc": correct / n,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.monotonic()
    print(
        f"Collecting {args.episodes} self-play heuristic battles "
        f"(max_concurrent={args.max_concurrent}, port={args.port})..."
    )
    episodes = asyncio.run(_collect_episodes(args))
    collect_elapsed = time.monotonic() - t0
    total_transitions = sum(len(ep) for ep in episodes)
    print(
        f"Collected {len(episodes)} trajectories / {total_transitions} decision transitions "
        f"in {collect_elapsed:.1f}s."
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

    train_obs, train_masks, train_actions, train_returns = _episodes_to_tensors(train_eps)
    val_obs, val_masks, val_actions, val_returns = _episodes_to_tensors(val_eps)
    print(
        f"Split: train={len(train_eps)} episodes ({train_obs.shape[0]} transitions), "
        f"val={len(val_eps)} episodes ({val_obs.shape[0]} transitions)"
    )

    if args.arch == "transformer":
        model: PolicyNet = EntityTransformerNet(
            d_model=args.hidden_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
        )
    else:
        model = SlotActorCriticNet(hidden_dim=args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    n_train = train_obs.shape[0]
    train_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train)
        train_loss_sum = 0.0
        for start in range(0, n_train, args.batch_size):
            idx = order[start : start + args.batch_size]
            b_obs = train_obs[idx]
            b_masks = train_masks[idx]
            b_actions = train_actions[idx]
            b_returns = train_returns[idx]

            logits, values = model(b_obs)
            policy_loss, _ = compute_masked_bc_loss(
                logits, b_masks, b_actions, args.label_smoothing
            )
            value_loss = F.mse_loss(values, b_returns)
            loss = policy_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += float(loss.item()) * idx.shape[0]

        train_loss = train_loss_sum / n_train
        val_metrics = _evaluate(
            model,
            val_obs,
            val_masks,
            val_actions,
            val_returns,
            args.batch_size,
            args.label_smoothing,
        )
        elapsed = time.monotonic() - train_start
        improved = ""
        if args.epochs == 1 or val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(args.save_path, model)
            improved = " [saved]"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_top1_acc={val_metrics['val_top1_acc']:.4f} | "
            f"val_entropy={val_metrics['val_entropy']:.4f} | "
            f"val_value_loss={val_metrics['val_value_loss']:.4f} | "
            f"elapsed={elapsed:.1f}s{improved}"
        )


if __name__ == "__main__":
    main()
