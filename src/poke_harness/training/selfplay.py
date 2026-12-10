"""Historical-pool Self-Play utilities and frozen snapshot opponent player."""

from __future__ import annotations

import copy
import random
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import EnsemblePolicyNet, PolicyNet
from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.features import encode_battle_state_for_dim
from poke_harness.core.state import cleanup_battle_history, extract_battle_state


def clone_state_dict_cpu(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return an isolated CPU deep copy of a PyTorch state_dict."""
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


class SnapshotPool:
    """Bounded historical policy pool that preserves an initial anchor snapshot."""

    def __init__(
        self,
        max_size: int = 12,
        latest_prob: float = 0.5,
        mode: str = "uniform",
        pfsp_power: float = 2.0,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if not (0.0 <= latest_prob <= 1.0):
            raise ValueError(
                f"latest_prob must be in [0.0, 1.0], got {latest_prob}"
            )
        if mode not in ("uniform", "pfsp"):
            raise ValueError(f"mode must be 'uniform' or 'pfsp', got {mode!r}")
        if pfsp_power < 0.0:
            raise ValueError(f"pfsp_power must be >= 0.0, got {pfsp_power}")
        self.max_size = max_size
        self.latest_prob = latest_prob
        self.mode = mode
        self.pfsp_power = pfsp_power
        self._pinned: list[tuple[str, dict[str, torch.Tensor] | nn.Module]] = []
        self._dynamic: deque[tuple[str, dict[str, torch.Tensor] | nn.Module]] = deque()
        # Laplace-smoothed [wins, games] initialized to 2.0 / 4.0 (0.5 win rate).
        self._stats: dict[str, list[float]] = {}

    def add(
        self,
        state_dict: dict[str, torch.Tensor] | None = None,
        tag: str = "",
        *,
        pinned: bool = False,
        external_model: nn.Module | None = None,
    ) -> None:
        """Store an isolated CPU state_dict copy or frozen external model under ``tag``."""
        if (state_dict is None) == (external_model is None):
            raise ValueError("Provide exactly one of state_dict or external_model.")
        if not tag or not tag.strip():
            raise ValueError("tag must be a non-empty string.")

        if not self._pinned and not self._dynamic:
            # Backward-compatible anchor rule: first entry is always pinned.
            pinned = True

        payload: dict[str, torch.Tensor] | nn.Module
        if state_dict is not None:
            payload = clone_state_dict_cpu(state_dict)
        else:
            assert external_model is not None
            external_model.eval()
            for param in external_model.parameters():
                param.requires_grad_(False)
            payload = external_model

        if pinned:
            self._pinned.append((tag, payload))
            dynamic_cap = max(0, self.max_size - len(self._pinned))
            while len(self._dynamic) > dynamic_cap:
                self._dynamic.popleft()
        else:
            dynamic_cap = max(0, self.max_size - len(self._pinned))
            if dynamic_cap > 0:
                self._dynamic.append((tag, payload))
                while len(self._dynamic) > dynamic_cap:
                    self._dynamic.popleft()

        self._stats.setdefault(tag, [2.0, 4.0])

    def record_chunk(self, tag: str, wins: int, games: int) -> None:
        """Update Laplace-smoothed win-rate statistics for pooled snapshot ``tag``."""
        if games <= 0:
            return
        entry = self._stats.setdefault(tag, [2.0, 4.0])
        entry[0] += float(wins)
        entry[1] += float(games)

    def get_win_rate(self, tag: str) -> float:
        """Return smoothed win rate against snapshot ``tag`` (default 0.5)."""
        entry = self._stats.get(tag)
        if entry is None or entry[1] <= 0.0:
            return 0.5
        return float(entry[0] / entry[1])

    def __len__(self) -> int:
        return len(self._pinned) + len(self._dynamic)

    @property
    def entries(self) -> list[tuple[str, dict[str, torch.Tensor] | nn.Module]]:
        """Return all pooled ``(tag, payload)`` entries (pinned first, then dynamic)."""
        return [*self._pinned, *self._dynamic]

    def sample(
        self, rng: random.Random
    ) -> tuple[str, dict[str, torch.Tensor] | nn.Module]:
        """Sample ``(tag, payload)`` from the pool, returning an isolated state_dict copy or model ref."""
        entries = self.entries
        if not entries:
            raise RuntimeError("Cannot sample from an empty SnapshotPool.")
        if len(entries) == 1:
            tag, payload = entries[0]
        elif rng.random() < self.latest_prob:
            tag, payload = entries[-1]
        elif self.mode == "pfsp":
            weights = [
                (1.0 - self.get_win_rate(tag)) ** self.pfsp_power + 0.05
                for tag, _ in entries
            ]
            tag, payload = rng.choices(entries, weights=weights, k=1)[0]
        else:
            tag, payload = rng.choice(entries)
        if isinstance(payload, dict):
            return tag, clone_state_dict_cpu(payload)
        return tag, payload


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
        self.internal_model: nn.Module = copy.deepcopy(model).to(self.device)
        self.internal_model.eval()
        for param in self.internal_model.parameters():
            param.requires_grad_(False)
        self.active_model: nn.Module = self.internal_model
        super().__init__(**kwargs)

    @property
    def model(self) -> nn.Module:
        """Return the currently active frozen model."""
        return self.active_model

    def load_snapshot(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Hot-swap weights from a pooled snapshot while keeping inference mode."""
        self.internal_model.load_state_dict(state_dict)
        self.internal_model.to(self.device)
        self.internal_model.eval()
        for param in self.internal_model.parameters():
            param.requires_grad_(False)
        self.active_model = self.internal_model

    def set_external_model(self, model: nn.Module) -> None:
        """Switch active opponent to a frozen external model (e.g., different architecture)."""
        model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.active_model = model

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Select a legal Showdown order using the currently active snapshot/model."""
        state = extract_battle_state(battle)
        mask = np.asarray(get_action_mask(battle), dtype=bool)
        if not mask.any():
            return self.choose_random_move(battle)

        if isinstance(self.active_model, EnsemblePolicyNet):
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            with torch.inference_mode():
                probs = self.active_model.select_probs_from_state(state, mask_t)
                if self.deterministic:
                    action_idx = int(
                        probs.masked_fill(~mask_t, -1.0).argmax(dim=-1).item()
                    )
                else:
                    action_idx = int(torch.distributions.Categorical(probs=probs).sample().item())
            return action_index_to_order(battle, action_idx)

        obs = encode_battle_state_for_dim(state, self.active_model.feature_dim)
        with torch.inference_mode():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = torch.as_tensor(
                mask, dtype=torch.bool, device=self.device
            ).unsqueeze(0)
            action_t, _, _ = self.active_model.act(
                obs_t, mask_t, deterministic=self.deterministic
            )
        return action_index_to_order(battle, int(action_t.item()))

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        try:
            super()._battle_finished_callback(battle)
        finally:
            cleanup_battle_history(getattr(battle, "battle_tag", None))
