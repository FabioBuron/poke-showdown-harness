"""PydanticAI-backed LLMHarnessPlayer for competitive Gen 1 Pokémon battles."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.models import Model

from poke_harness.core.harness import AgentDecision, HarnessPlayer
from poke_harness.core.state import BattleState
from poke_harness.core.storage import MetricsStore

logger = logging.getLogger(__name__)


def _sanitize_error(exc: BaseException) -> str:
    """Mask Google/Gemini API keys if present in an exception message."""
    msg = str(exc)
    for env_var in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        secret = os.environ.get(env_var, "")
        if secret:
            msg = msg.replace(secret, "***")
    return msg

LLM_EXCLUDED_MOVE_FIELDS: frozenset[str] = frozenset(
    {
        "inflicts_sleep",
        "inflicts_paralyze",
        "inflicts_other_status",
        "is_heal",
        "is_self_boost",
        "has_priority",
        "is_self_ko",
        "status_move_blocked",
        "heal_net_gain",
        "is_partial_trap",
    }
)

_LLM_BENCH_EXCLUDED_FIELDS: set[str] = {
    "opp_expected_damage_vs_bench",
    "bench_max_expected_damage_vs_opp",
    "bench_is_safe_pivot",
}


_LLM_BELIEF_FIELDS: set[str] = {
    "prob_sleep",
    "prob_para",
    "prob_explosion",
    "prob_recovery",
    "prob_setup",
    "prob_freeze_ice",
    "expected_unrevealed_max_dmg",
}
_LLM_BENCH_BELIEF_FIELDS: set[str] = {
    "prob_sleep",
    "prob_para",
    "prob_explosion",
    "prob_recovery",
    "prob_setup",
    "prob_freeze_ice",
}


def serialize_state_for_llm(state: BattleState) -> str:
    """Serialize ``BattleState`` for the LLM prompt without redundant move boolean flags."""
    payload = state.model_dump(
        exclude={
            "history": True,
            "my_sleep_turns_norm": True,
            "opp_sleep_turns_norm": True,
            "my_toxic_counter_norm": True,
            "opp_toxic_counter_norm": True,
            "opp_must_recharge": True,
            "my_consecutive_switches_norm": True,
            "my_moves": {"__all__": set(LLM_EXCLUDED_MOVE_FIELDS)},
            "my_bench": {"__all__": _LLM_BENCH_EXCLUDED_FIELDS},
            "my_active": _LLM_BELIEF_FIELDS,
            "opponent_active": {"offensive_multiplier", "defensive_multiplier", *_LLM_BELIEF_FIELDS},
            "opponent_bench": {"__all__": _LLM_BENCH_BELIEF_FIELDS},
        }
    )
    return json.dumps(payload, separators=(",", ":"))


_SYSTEM_INSTRUCTIONS = """\
You are a competitive Gen 1 Pokémon battle agent.
Analyze the provided BattleState JSON and select the optimal action.
Key precomputed fields:
- global: `outspeeds` (1.0=you are faster, 0.0=opponent is faster, 0.5=tie, accounting for level, boosts, and paralysis), `opponent_has_sleep` (Sleep Clause), `opponent_has_freeze` (Freeze Clause), `opp_unrevealed_count` (unrevealed opponent Pokémon), `opp_max_expected_damage` / `opp_can_ko_me` (opponent threat on your active), `opp_has_revealed_recovery`, `opp_has_revealed_status`.
- my_moves: `expected_damage` (real Gen 1 damage estimate as fraction of opponent max HP, accounting for level, STAB, effectiveness, burn, screens, and stat boosts/defenses), `kills_opponent`, `type_multiplier`, `is_stab`, `base_power`, `accuracy`, `category`, `pp_fraction`.
- my_active / opponent_active: `hp_fraction`, `level`, `types`, `status`, `boosts`, base stats (`base_hp`, `base_atk`, `base_def`, `base_spa`, `base_spd`, `base_speed`), volatiles/screens (`has_substitute`, `is_confused`, `has_leech_seed`, `is_trapped`, `has_reflect`, `has_light_screen`), plus `offensive_multiplier` and `defensive_multiplier` on `my_active`.
- my_bench: `offensive_multiplier`, `defensive_multiplier`, `bench_outspeeds`, `can_switch`, `fainted`, `is_burned_or_poisoned`.
- opponent_bench: revealed opponent Pokémon (`hp_fraction`, `is_fainted`, `is_incapacitated`, `is_paralyzed`, `offensive_vs_my_active`, `defensive_vs_my_active`).
- `force_switch`: when true, you must switch to a healthy bench Pokémon with `can_switch=true`.

Rules:
1. Choose `action_id` strictly from the provided `legal_action_ids` list (exact string match).
2. Provide a concise 1-sentence `reasoning` justifying your choice.
"""


class TurnDecision(BaseModel):
    """Structured turn decision returned by the PydanticAI agent."""

    reasoning: str = Field(description="Brief 1-sentence justification for the chosen action.")
    action_id: str = Field(description="Exact action ID from legal_action_ids.")


@dataclass
class TurnDeps:
    """Dependencies passed to each PydanticAI turn evaluation."""

    legal_action_ids: list[str]


class LLMHarnessPlayer(HarnessPlayer):
    """HarnessPlayer that delegates action selection to a PydanticAI Agent."""

    def __init__(
        self,
        agent_name: str,
        metrics_store: MetricsStore,
        model_name: str | Model = "google-gla:gemini-2.5-flash",
        retries: int = 1,
        retry_wait_seconds: float = 1.5,
        api_retry_attempts: int = 1,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.retries = retries
        self.retry_wait_seconds = retry_wait_seconds
        self.api_retry_attempts = api_retry_attempts
        self._executor: ThreadPoolExecutor | None = None
        self._worker_loop: asyncio.AbstractEventLoop | None = None
        super().__init__(agent_name=agent_name, metrics_store=metrics_store, **kwargs)

        self.agent: Agent[TurnDeps, TurnDecision] = Agent(
            model=model_name,
            deps_type=TurnDeps,
            output_type=TurnDecision,
            retries=retries,
            instructions=_SYSTEM_INSTRUCTIONS,
        )

        @self.agent.output_validator
        def _validate_action_id(
            ctx: RunContext[TurnDeps],
            output: TurnDecision,
        ) -> TurnDecision:
            if output.action_id not in ctx.deps.legal_action_ids:
                raise ModelRetry(
                    f"Invalid action_id '{output.action_id}'. "
                    f"Choose one of the exact legal_action_ids: {ctx.deps.legal_action_ids}"
                )
            return output

    def _run_in_worker(self, prompt: str, deps: TurnDeps) -> Any:
        """Bind a persistent event loop on the worker thread and run the agent."""
        if self._worker_loop is None or self._worker_loop.is_closed():
            self._worker_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._worker_loop)
        return self.agent.run_sync(prompt, deps=deps)

    def _run_agent_sync(self, prompt: str, deps: TurnDeps) -> Any:
        """Run the PydanticAI agent synchronously, safe inside an active asyncio loop."""
        try:
            asyncio.get_running_loop()
            loop_running = True
        except RuntimeError:
            loop_running = False

        if not loop_running:
            return self._run_in_worker(prompt, deps)

        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="llm-agent",
            )
        return self._executor.submit(self._run_in_worker, prompt, deps).result()

    def _close_worker_loop(self) -> None:
        if self._worker_loop is not None:
            if not self._worker_loop.is_closed():
                self._worker_loop.close()
            self._worker_loop = None
        asyncio.set_event_loop(None)

    def close(self) -> None:
        """Shut down the worker executor and close its persistent event loop."""
        if self._executor is not None:
            try:
                if self._worker_loop is not None:
                    self._executor.submit(self._close_worker_loop).result()
            finally:
                self._executor.shutdown(wait=True)
                self._executor = None
        elif self._worker_loop is not None:
            self._close_worker_loop()

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        if not legal_action_ids:
            return AgentDecision(action_id=None, retries=0, used_fallback=True)
        if len(legal_action_ids) == 1 or sum(action_mask) == 1:
            return AgentDecision(
                action_id=legal_action_ids[0],
                retries=0,
                used_fallback=False,
                input_tokens=0,
                output_tokens=0,
            )

        prompt = (
            f"BattleState:\n{serialize_state_for_llm(state)}\n\n"
            f"legal_action_ids: {legal_action_ids}"
        )
        deps = TurnDeps(legal_action_ids=legal_action_ids)

        total_attempts = 1 + max(0, self.api_retry_attempts)
        for attempt in range(total_attempts):
            try:
                result = self._run_agent_sync(prompt, deps)
                usage = result.usage
                input_tokens = int(usage.input_tokens or 0)
                output_tokens = int(usage.output_tokens or 0)
                retries = max(0, (usage.requests or 1) - 1) + attempt
                return AgentDecision(
                    action_id=result.output.action_id,
                    retries=retries,
                    used_fallback=False,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            except (UnexpectedModelBehavior, Exception) as exc:
                sanitized = _sanitize_error(exc)
                if attempt + 1 < total_attempts:
                    logger.warning(
                        "LLM turn error for %s (turn %s, attempt %d/%d): %s: %s. "
                        "Waiting %.2fs before retrying.",
                        self.agent_name,
                        state.turn,
                        attempt + 1,
                        total_attempts,
                        type(exc).__name__,
                        sanitized,
                        self.retry_wait_seconds,
                    )
                    if self.retry_wait_seconds > 0:
                        time.sleep(self.retry_wait_seconds)
                else:
                    logger.warning(
                        "LLM turn error for %s (turn %s, attempt %d/%d): %s: %s. "
                        "All attempts exhausted; using automatic fallback.",
                        self.agent_name,
                        state.turn,
                        attempt + 1,
                        total_attempts,
                        type(exc).__name__,
                        sanitized,
                    )

        return AgentDecision(
            action_id="",
            retries=self.retries,
            used_fallback=True,
            input_tokens=0,
            output_tokens=0,
        )
