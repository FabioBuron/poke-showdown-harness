"""Historical-pool Self-Play utilities and frozen snapshot opponent player."""

from __future__ import annotations

import copy
import random
from collections import deque
from typing import Any

import numpy as np
import torch
from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import PolicyNet
from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.features import encode_battle_state_for_dim
from poke_harness.core.state import extract_battle_state


def clone_state_dict_cpu(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return an isolated CPU deep copy of a PyTorch state_dict."""
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


class SnapshotPool:
    """Bounded historical policy pool that preserves an initial anchor snapshot."""

    def __init__(self, max_size: int = 12, latest_prob: float = 0.5) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if not (0.0 <= latest_prob <= 1.0):
            raise ValueError(
                f"latest_prob must be in [0.0, 1.0], got {latest_prob}"
            )
        self.max_size = max_size
        self.latest_prob = latest_prob
        self._anchor: tuple[str, dict[str, torch.Tensor]] | None = None
        self._recent: deque[tuple[str, dict[str, torch.Tensor]]] = deque(
            maxlen=max(0, max_size - 1)
        )

    def add(self, state_dict: dict[str, torch.Tensor], tag: str) -> None:
        """Store an isolated CPU copy of ``state_dict`` under ``tag``."""
        cloned = clone_state_dict_cpu(state_dict)
        if self._anchor is None:
            self._anchor = (tag, cloned)
        elif self.max_size > 1:
            self._recent.append((tag, cloned))

    def __len__(self) -> int:
        if self._anchor is None:
            return 0
        return 1 + len(self._recent)

    @property
    def entries(self) -> list[tuple[str, dict[str, torch.Tensor]]]:
        """Return all pooled ``(tag, state_dict)`` entries with anchor at index 0."""
        if self._anchor is None:
            return []
        return [self._anchor, *self._recent]

    def sample(self, rng: random.Random) -> tuple[str, dict[str, torch.Tensor]]:
        """Sample ``(tag, state_dict)`` from the pool, returning an isolated copy."""
        entries = self.entries
        if not entries:
            raise RuntimeError("Cannot sample from an empty SnapshotPool.")
        if len(entries) == 1:
            tag, sd = entries[0]
            return tag, clone_state_dict_cpu(sd)
        if rng.random() < self.latest_prob:
            tag, sd = entries[-1]
        else:
            tag, sd = rng.choice(entries)
        return tag, clone_state_dict_cpu(sd)


class SelfPlayPoolPlayer(Player):
    """Lightweight frozen neural opponent for Self-Play without DuckDB writes."""

    def __init__(
        self,
        model: PolicyNet,
        *,
        deterministic: bool = False,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        self.device = torch.device(device)
        self.deterministic = deterministic
        self.model = copy.deepcopy(model).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        super().__init__(**kwargs)

    def load_snapshot(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Hot-swap weights from a pooled snapshot while keeping inference mode."""
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Select a legal Showdown order using the currently loaded snapshot."""
        state = extract_battle_state(battle)
        obs = encode_battle_state_for_dim(state, self.model.feature_dim)
        mask = np.asarray(get_action_mask(battle), dtype=bool)
        if not mask.any():
            return self.choose_random_move(battle)

        with torch.no_grad():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = torch.as_tensor(
                mask, dtype=torch.bool, device=self.device
            ).unsqueeze(0)
            action_t, _, _ = self.model.act(
                obs_t, mask_t, deterministic=self.deterministic
            )
        return action_index_to_order(battle, int(action_t.item()))
