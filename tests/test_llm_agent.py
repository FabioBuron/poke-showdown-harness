from __future__ import annotations

import asyncio
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from poke_env.battle import Move, Pokemon
from poke_env.player.battle_order import BattleOrder
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from poke_harness.agents.llm_agent import (
    LLM_EXCLUDED_MOVE_FIELDS,
    LLMHarnessPlayer,
    serialize_state_for_llm,
)
from poke_harness.core.actions import get_legal_action_ids
from poke_harness.core.state import extract_battle_state
from poke_harness.core.storage import MetricsStore


def _make_pokemon(
    species: str,
    *,
    move_ids: list[str] | None = None,
    hp: str = "100/100",
    active: bool = False,
) -> Pokemon:
    pokemon = Pokemon(gen=1, species=species)
    for move_id in move_ids or []:
        pokemon._moves[move_id] = Move(move_id, gen=1)
    pokemon.set_hp(hp)
    pokemon._active = active
    return pokemon


def _make_battle(
    *,
    battle_tag: str = "battle-gen1randombattle-llm-1",
    turn: int = 1,
) -> Any:
    pikachu = _make_pokemon(
        "pikachu",
        move_ids=["thunderbolt", "thunderwave"],
        hp="80/100",
        active=True,
    )
    snorlax = _make_pokemon("snorlax", move_ids=["bodyslam"], hp="100/100")
    opp_active = _make_pokemon("gyarados", hp="50/100", active=True)

    moves = [
        Move("thunderbolt", gen=1),
        Move("thunderwave", gen=1),
    ]
    switches = [snorlax]

    return SimpleNamespace(
        battle_tag=battle_tag,
        turn=turn,
        active_pokemon=pikachu,
        opponent_active_pokemon=opp_active,
        available_moves=moves,
        available_switches=switches,
        team={
            "p1: Pikachu": pikachu,
            "p1: Snorlax": snorlax,
        },
        opponent_team={
            "p2: Gyarados": opp_active,
        },
        force_switch=False,
        won=None,
        opponent_username="opponent-bot",
        max_team_size=6,
    )


def _tool_response(info: AgentInfo, action_id: str, reasoning: str) -> ModelResponse:
    tool_name = info.output_tools[0].name
    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name=tool_name,
                args={"reasoning": reasoning, "action_id": action_id},
            )
        ]
    )


class TestLLMHarnessPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MetricsStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def _fetch_turns(self) -> list[tuple[Any, ...]]:
        return self.store._require_conn().execute(
            """
            SELECT chosen_action, retries, used_fallback, input_tokens, output_tokens
            FROM turns
            ORDER BY turn_number ASC
            """
        ).fetchall()

    def test_legal_action_on_first_attempt(self) -> None:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return _tool_response(info, "move:thunderbolt", "Super effective STAB.")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(turn=1)
        order = player.choose_move(battle)

        self.assertIsInstance(order, BattleOrder)
        self.assertIs(order.order, battle.available_moves[0])

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, input_tokens, output_tokens = rows[0]
        self.assertEqual(chosen_action, "move:thunderbolt")
        self.assertEqual(retries, 0)
        self.assertFalse(used_fallback)
        self.assertGreater(input_tokens, 0)
        self.assertGreater(output_tokens, 0)

    def test_illegal_then_legal_triggers_output_validator_retry(self) -> None:
        attempts = 0
        retry_messages: list[str] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return _tool_response(info, "move:hyperbeam", "Try an illegal move.")

            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if isinstance(part, (RetryPromptPart, ToolReturnPart)):
                            retry_messages.append(str(part.content))
            return _tool_response(info, "switch:snorlax", "Switch to Snorlax safely.")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=2,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(turn=2)
        legal_ids = get_legal_action_ids(battle)
        order = player.choose_move(battle)

        self.assertIsInstance(order, BattleOrder)
        self.assertEqual(attempts, 2)
        self.assertTrue(retry_messages)
        for legal_id in legal_ids:
            self.assertIn(legal_id, retry_messages[-1])

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, _, _ = rows[0]
        self.assertEqual(chosen_action, "switch:snorlax")
        self.assertEqual(retries, 1)
        self.assertFalse(used_fallback)

    def test_always_illegal_exhausts_retries_and_falls_back(self) -> None:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return _tool_response(info, "move:splash", "Always illegal.")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=2,
            retry_wait_seconds=0.0,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(turn=3)
        legal_ids = get_legal_action_ids(battle)
        order = player.choose_move(battle)

        self.assertIsInstance(order, BattleOrder)
        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, _, _ = rows[0]
        self.assertIn(chosen_action, legal_ids)
        self.assertEqual(retries, 2)
        self.assertTrue(used_fallback)

    def test_api_exception_falls_back_gracefully(self) -> None:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise RuntimeError("Simulated API outage")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            retry_wait_seconds=0.0,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(turn=4)
        legal_ids = get_legal_action_ids(battle)
        order = player.choose_move(battle)

        self.assertIsInstance(order, BattleOrder)
        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, input_tokens, output_tokens = rows[0]
        self.assertIn(chosen_action, legal_ids)
        self.assertEqual(retries, 1)
        self.assertTrue(used_fallback)
        self.assertEqual(input_tokens, 0)
        self.assertEqual(output_tokens, 0)

    def test_choose_move_inside_active_asyncio_event_loop(self) -> None:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return _tool_response(info, "move:thunderwave", "Paralyze the foe.")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            start_listening=False,
        )
        self.addCleanup(player.close)

        worker_snapshots: list[tuple[int, int, int]] = []
        orig_run_in_worker = player._run_in_worker

        def spy_run_in_worker(prompt: str, deps: Any) -> Any:
            result = orig_run_in_worker(prompt, deps)
            worker_snapshots.append(
                (
                    threading.get_ident(),
                    id(player._worker_loop),
                    id(player._executor),
                )
            )
            return result

        player._run_in_worker = spy_run_in_worker  # type: ignore[method-assign]

        async def _run_turns() -> list[BattleOrder]:
            orders = []
            for turn in (1, 2, 3):
                battle = _make_battle(turn=turn)
                orders.append(player.choose_move(battle))
            return orders

        try:
            orders = asyncio.run(_run_turns())
        finally:
            player.close()
            player.close()  # idempotent

        self.assertIsNone(player._executor)
        self.assertIsNone(player._worker_loop)
        self.assertEqual(len(worker_snapshots), 3)
        self.assertEqual(len(set(worker_snapshots)), 1)

        self.assertEqual(len(orders), 3)
        for order in orders:
            self.assertIsInstance(order, BattleOrder)

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 3)
        for chosen_action, retries, used_fallback, _, _ in rows:
            self.assertEqual(chosen_action, "move:thunderwave")
            self.assertEqual(retries, 0)
            self.assertFalse(used_fallback)

    def test_transient_api_error_waits_and_recovers_on_retry(self) -> None:
        calls = 0

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("503 UNAVAILABLE")
            return _tool_response(info, "move:thunderbolt", "Recover after backoff.")

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            retry_wait_seconds=1.5,
            api_retry_attempts=1,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(turn=5)

        with (
            patch("poke_harness.agents.llm_agent.time.sleep") as mock_sleep,
            self.assertLogs("poke_harness.agents.llm_agent", level="WARNING") as logs,
        ):
            order = player.choose_move(battle)

        self.assertIsInstance(order, BattleOrder)
        self.assertEqual(calls, 2)
        mock_sleep.assert_called_once_with(1.5)
        self.assertTrue(any("503 UNAVAILABLE" in msg for msg in logs.output))

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, input_tokens, output_tokens = rows[0]
        self.assertEqual(chosen_action, "move:thunderbolt")
        self.assertEqual(retries, 1)
        self.assertFalse(used_fallback)
        self.assertGreater(input_tokens, 0)
        self.assertGreater(output_tokens, 0)

    def test_llm_prompt_includes_tactical_fields_and_excludes_redundant_flags(self) -> None:
        captured_prompts: list[str] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if hasattr(part, "content") and isinstance(part.content, str):
                            captured_prompts.append(part.content)
            return _tool_response(info, "move:thunderbolt", "Use STAB Thunderbolt.")

        battle = _make_battle(turn=6)
        state = extract_battle_state(battle)
        serialized = serialize_state_for_llm(state)
        for excluded in LLM_EXCLUDED_MOVE_FIELDS:
            self.assertNotIn(excluded, serialized)
        for expected_key in (
            "outspeeds",
            "opponent_has_sleep",
            "opponent_has_freeze",
            "opp_unrevealed_count",
            "opp_max_expected_damage",
            "opp_can_ko_me",
            "opp_has_revealed_recovery",
            "opp_has_revealed_status",
            "has_substitute",
            "has_reflect",
            "has_light_screen",
            "pp_fraction",
            "opponent_bench",
            "expected_damage",
            "base_hp",
            "base_atk",
            "base_def",
            "base_spa",
            "base_spd",
            "offensive_multiplier",
            "defensive_multiplier",
        ):
            self.assertIn(expected_key, serialized)

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            start_listening=False,
        )
        self.addCleanup(player.close)
        player.choose_move(battle)

        self.assertTrue(captured_prompts)
        prompt_text = captured_prompts[0]
        self.assertIn("outspeeds", prompt_text)
        self.assertIn("opponent_has_sleep", prompt_text)
        self.assertIn("expected_damage", prompt_text)
        for excluded in LLM_EXCLUDED_MOVE_FIELDS:
            self.assertNotIn(excluded, prompt_text)

    def test_single_legal_action_short_circuits_without_calling_llm(self) -> None:
        calls = 0

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            return _tool_response(info, "move:thunderbolt", "Should not be called.")

        pikachu = _make_pokemon(
            "pikachu",
            move_ids=["thunderbolt"],
            hp="80/100",
            active=True,
        )
        opp_active = _make_pokemon("gyarados", hp="50/100", active=True)
        battle = SimpleNamespace(
            battle_tag="battle-gen1randombattle-llm-single",
            turn=7,
            active_pokemon=pikachu,
            opponent_active_pokemon=opp_active,
            available_moves=[Move("thunderbolt", gen=1)],
            available_switches=[],
            team={"p1: Pikachu": pikachu},
            opponent_team={"p2: Gyarados": opp_active},
            force_switch=False,
            won=None,
            opponent_username="opponent-bot",
            max_team_size=6,
        )

        player = LLMHarnessPlayer(
            agent_name="llm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            start_listening=False,
        )
        self.addCleanup(player.close)

        order = player.choose_move(battle)
        self.assertIsInstance(order, BattleOrder)
        self.assertEqual(calls, 0)

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, retries, used_fallback, input_tokens, output_tokens = rows[0]
        self.assertEqual(chosen_action, "move:thunderbolt")
        self.assertEqual(retries, 0)
        self.assertFalse(used_fallback)
        self.assertEqual(input_tokens, 0)
        self.assertEqual(output_tokens, 0)
