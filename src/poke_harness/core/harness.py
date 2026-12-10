"""Base HarnessPlayer integrating battle state extraction, action mapping, and DuckDB metrics."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder

from poke_harness.core.actions import (
    action_id_to_order,
    get_action_mask,
    get_legal_action_ids,
)
from poke_harness.core.state import BattleState, extract_battle_state
from poke_harness.core.storage import MetricsStore


def _utc_now_naive() -> datetime:
    """Return current UTC time as a naive datetime."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class AgentDecision:
    """Structured decision returned by an agent's select_action implementation."""

    action_id: str | None
    retries: int = 0
    used_fallback: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class HarnessPlayer(Player):
    """Base poke-env Player that extracts state, validates actions, and logs metrics to DuckDB."""

    def __init__(
        self,
        agent_name: str,
        metrics_store: MetricsStore | None = None,
        opponent_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.agent_name = agent_name
        self.metrics_store = metrics_store
        self.opponent_name = opponent_name
        self._battle_started_at: dict[str, datetime] = {}
        self.total_turns_played: int = 0
        self.total_latency_ms: float = 0.0
        self.total_fallbacks_count: int = 0
        super().__init__(**kwargs)

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        """Select an action given the extracted battle state and legal action metadata."""
        raise NotImplementedError

    def _resolve_order(
        self,
        battle: AbstractBattle,
        decision: AgentDecision,
        legal_ids: list[str],
    ) -> tuple[BattleOrder, str, bool]:
        """Translate decision.action_id into a legal BattleOrder, falling back if invalid."""
        used_fallback = bool(decision.used_fallback)
        if decision.action_id is not None:
            try:
                order = action_id_to_order(battle, decision.action_id)
                return order, decision.action_id, used_fallback
            except Exception:
                pass

        used_fallback = True
        if legal_ids:
            fallback_id = random.choice(legal_ids)
            return action_id_to_order(battle, fallback_id), fallback_id, used_fallback

        return self.choose_random_move(battle), "fallback:random", used_fallback

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Extract state, invoke select_action, validate order, and record turn metrics."""
        if battle.battle_tag not in self._battle_started_at:
            self._battle_started_at[battle.battle_tag] = _utc_now_naive()

        state = extract_battle_state(battle)
        mask = get_action_mask(battle)
        legal_ids = get_legal_action_ids(battle)

        start = time.perf_counter()
        try:
            decision = self.select_action(state, legal_ids, mask)
        except Exception:
            decision = AgentDecision(action_id=None, used_fallback=True)
        latency_ms = (time.perf_counter() - start) * 1000.0

        order, chosen_action, used_fallback = self._resolve_order(
            battle, decision, legal_ids
        )
        self.total_turns_played += 1
        self.total_latency_ms += latency_ms
        if used_fallback:
            self.total_fallbacks_count += 1

        if self.metrics_store is not None:
            self.metrics_store.log_turn(
                battle_id=battle.battle_tag,
                turn_number=int(battle.turn),
                agent_name=self.agent_name,
                chosen_action=chosen_action,
                latency_ms=latency_ms,
                retries=decision.retries,
                used_fallback=used_fallback,
                input_tokens=decision.input_tokens,
                output_tokens=decision.output_tokens,
            )
        return order

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        """Persist battle outcome and remaining Pokemon counts when a battle finishes."""
        super()._battle_finished_callback(battle)

        my_remaining_pokemon = sum(
            1 for p in battle.team.values() if not p.fainted
        )
        total_opp = max(battle.max_team_size or 6, len(battle.opponent_team))
        fainted_opp = sum(
            1 for p in battle.opponent_team.values() if p.fainted
        )
        opponent_remaining_pokemon = max(0, total_opp - fainted_opp)

        finished_at = _utc_now_naive()
        started_at = self._battle_started_at.pop(battle.battle_tag, finished_at)
        opponent_name = self.opponent_name or battle.opponent_username or "unknown"

        if self.metrics_store is not None:
            self.metrics_store.log_battle(
                battle_id=battle.battle_tag,
                agent_name=self.agent_name,
                opponent_name=opponent_name,
                won=bool(battle.won),
                total_turns=int(battle.turn),
                my_remaining_pokemon=my_remaining_pokemon,
                opponent_remaining_pokemon=opponent_remaining_pokemon,
                started_at=started_at,
                finished_at=finished_at,
            )


class RandomHarnessPlayer(HarnessPlayer):
    """Baseline HarnessPlayer that picks uniformly at random from legal action IDs."""

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        if not legal_action_ids:
            return AgentDecision(action_id=None)
        return AgentDecision(action_id=random.choice(legal_action_ids))
