from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from poke_env.battle import Move, Pokemon, Status
from poke_env.player.battle_order import BattleOrder
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage

from poke_harness.agents.llm_agent import (
    CACHE_FRIENDLY_SYSTEM_PROMPT,
    COMPACT_SYSTEM_PROMPT,
    HARNESS_VERSION,
    LLM_EXCLUDED_MOVE_FIELDS,
    AsyncRateLimiter,
    LLMHarnessPlayer,
    TurnDecision,
    _extract_cached_tokens,
    _sanitize_error,
    estimate_token_count,
    get_system_prompt,
    serialize_state_for_llm,
)
from poke_harness.core.actions import get_legal_action_ids
from poke_harness.core.gen1_randbats import get_species_move_pool
from poke_harness.core.state import BattleHistoryTracker, extract_battle_state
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

    def test_cache_friendly_system_prompt_size_and_byte_identity_across_turns_and_battles(self) -> None:
        captured_instructions: list[str] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            captured_instructions.append(info.instructions or "")
            return _tool_response(info, "move:thunderbolt", "Static prefix check.")

        self.assertGreater(estimate_token_count(CACHE_FRIENDLY_SYSTEM_PROMPT), 1050)
        self.assertGreaterEqual(estimate_token_count(CACHE_FRIENDLY_SYSTEM_PROMPT), 1100)
        self.assertGreater(len(CACHE_FRIENDLY_SYSTEM_PROMPT) // 4, 1050)
        self.assertEqual(get_system_prompt(True), CACHE_FRIENDLY_SYSTEM_PROMPT)
        self.assertEqual(get_system_prompt(False), COMPACT_SYSTEM_PROMPT)

        player = LLMHarnessPlayer(
            agent_name="llm-cache-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            cache_friendly=True,
            start_listening=False,
        )
        self.addCleanup(player.close)

        # Battle 1, Turn 1
        battle_1_t1 = _make_battle(battle_tag="battle-gen1randombattle-cache-1", turn=1)
        player.choose_move(battle_1_t1)

        # Battle 1, Turn 4 (different HP, different species, revealed opponent move)
        battle_1_t4 = _make_battle(battle_tag="battle-gen1randombattle-cache-1", turn=4)
        battle_1_t4.active_pokemon.set_hp("35/100")
        battle_1_t4.opponent_active_pokemon = _make_pokemon(
            "alakazam", move_ids=["psychic"], hp="65/100", active=True
        )
        battle_1_t4.opponent_team = {"p2: Alakazam": battle_1_t4.opponent_active_pokemon}
        player.choose_move(battle_1_t4)

        # Battle 2, Turn 2 (completely distinct battle tag & opponent)
        battle_2_t2 = _make_battle(battle_tag="battle-gen1randombattle-cache-2", turn=2)
        battle_2_t2.opponent_active_pokemon = _make_pokemon(
            "tauros", move_ids=["bodyslam", "earthquake"], hp="90/100", active=True
        )
        battle_2_t2.opponent_team = {"p2: Tauros": battle_2_t2.opponent_active_pokemon}
        player.choose_move(battle_2_t2)

        self.assertEqual(len(captured_instructions), 3)
        self.assertEqual(len(set(captured_instructions)), 1)
        prefix = captured_instructions[0]
        self.assertEqual(prefix, CACHE_FRIENDLY_SYSTEM_PROMPT)
        self.assertEqual(player.system_prompt, CACHE_FRIENDLY_SYSTEM_PROMPT)

        # Zero dynamic battle/turn leaks in the cached static prefix.
        for dynamic_leak in ("gyarados", "alakazam", "tauros", "pikachu", "cache-1", "cache-2"):
            self.assertNotIn(dynamic_leak, prefix.lower())
        for rule_keyword in (
            "Sleep Clause",
            "Freeze Clause",
            "BaseSpeed / 512",
            "0.25x",
            "Hyper Beam",
            "Ghost -> Psychic",
            "Blizzard",
        ):
            self.assertIn(rule_keyword, prefix)

        compact_player = LLMHarnessPlayer(
            agent_name="llm-compact-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            cache_friendly=False,
            start_listening=False,
        )
        self.addCleanup(compact_player.close)
        self.assertEqual(compact_player.system_prompt, COMPACT_SYSTEM_PROMPT)

    def test_randbats_pool_injected_without_hidden_move_leakage(self) -> None:
        captured_prompts: list[str] = []

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            for msg in messages:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if hasattr(part, "content") and isinstance(part.content, str):
                            captured_prompts.append(part.content)
            return _tool_response(info, "move:thunderbolt", "Respect unrevealed moves.")

        battle = _make_battle(battle_tag="battle-randbats-pool", turn=3)
        opp_active = _make_pokemon(
            "gyarados", move_ids=["blizzard"], hp="70/100", active=True
        )
        opp_bench_snorlax = _make_pokemon(
            "snorlax", move_ids=["amnesia", "bodyslam"], hp="100/100"
        )
        opp_bench_tauros = _make_pokemon(
            "tauros",
            move_ids=["blizzard", "bodyslam", "earthquake", "hyperbeam"],
            hp="55/100",
        )
        battle.opponent_active_pokemon = opp_active
        battle.opponent_team = {
            "p2: Gyarados": opp_active,
            "p2: Snorlax": opp_bench_snorlax,
            "p2: Tauros": opp_bench_tauros,
        }

        # Attach hypothetical hidden opp_battle that MUST be ignored (Strict Fair Play).
        hidden_moves_a = ["thunderbolt", "bodyslam", "surf"]
        battle.opp_battle = SimpleNamespace(
            active_pokemon=_make_pokemon("gyarados", move_ids=hidden_moves_a, active=True)
        )
        serialized_a = serialize_state_for_llm(extract_battle_state(battle))

        # Changing hidden opp_battle to completely different moves must produce identical prompt JSON.
        battle.opp_battle = SimpleNamespace(
            active_pokemon=_make_pokemon(
                "gyarados", move_ids=["hydropump", "hyperbeam", "splash"], active=True
            )
        )
        serialized_b = serialize_state_for_llm(extract_battle_state(battle))
        self.assertEqual(serialized_a, serialized_b)
        self.assertNotIn("splash", serialized_a)

        player = LLMHarnessPlayer(
            agent_name="llm-randbats-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            start_listening=False,
        )
        self.addCleanup(player.close)
        player.choose_move(battle)
        self.assertTrue(captured_prompts)

        state_json_str = captured_prompts[0].split("BattleState:\n", 1)[1].split("\n\nlegal_action_ids:", 1)[0]
        payload = json.loads(state_json_str)

        self.assertNotIn("revealed_moves", payload["my_active"])
        self.assertNotIn("possible_unrevealed_moves", payload["my_active"])

        opp_act_payload = payload["opponent_active"]
        self.assertEqual(opp_act_payload["revealed_moves"], ["blizzard"])
        self.assertEqual(opp_act_payload["slots_remaining"], 3)
        self.assertEqual(
            set(opp_act_payload["possible_unrevealed_moves"]),
            set(get_species_move_pool("gyarados")) - {"blizzard"},
        )

        bench_by_species = {entry["species"]: entry for entry in payload["opponent_bench"]}
        snorlax_entry = bench_by_species["snorlax"]
        self.assertEqual(snorlax_entry["revealed_moves"], ["amnesia", "bodyslam"])
        self.assertEqual(snorlax_entry["slots_remaining"], 2)
        self.assertEqual(
            set(snorlax_entry["possible_unrevealed_moves"]),
            set(get_species_move_pool("snorlax")) - {"amnesia", "bodyslam"},
        )

        tauros_entry = bench_by_species["tauros"]
        self.assertEqual(tauros_entry["slots_remaining"], 0)
        self.assertEqual(tauros_entry["possible_unrevealed_moves"], [])

    def test_cached_tokens_extraction_and_usage_stats_tracking(self) -> None:
        self.assertEqual(_extract_cached_tokens(None), 0)
        self.assertEqual(_extract_cached_tokens(RunUsage(input_tokens=2000, cache_read_tokens=1500)), 1500)
        self.assertEqual(
            _extract_cached_tokens(SimpleNamespace(cache_read_input_tokens=1234)),
            1234,
        )
        self.assertEqual(
            _extract_cached_tokens(SimpleNamespace(details={"prompt_cache_hit_tokens": 900})),
            900,
        )
        self.assertEqual(
            _extract_cached_tokens(SimpleNamespace(prompt_tokens_details={"cached_tokens": 777})),
            777,
        )

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return _tool_response(info, "move:thunderbolt", "Cached run.")

        player = LLMHarnessPlayer(
            agent_name="llm-usage-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            start_listening=False,
        )
        self.addCleanup(player.close)

        fake_result = SimpleNamespace(
            output=SimpleNamespace(action_id="move:thunderbolt", reasoning="Fast KO."),
            usage=RunUsage(
                input_tokens=2000,
                output_tokens=25,
                cache_read_tokens=1600,
                requests=1,
            ),
        )
        battle = _make_battle(battle_tag="battle-cached-usage", turn=1)
        with patch.object(player, "_run_agent_sync", return_value=fake_result):
            decision = player.select_action(
                extract_battle_state(battle),
                get_legal_action_ids(battle),
                [True, True],
            )

        self.assertEqual(decision.cached_tokens, 1600)
        stats = player.get_usage_stats()
        self.assertEqual(stats["total_llm_turns"], 1)
        self.assertEqual(stats["cache_hit_turns"], 1)
        self.assertEqual(stats["total_input_tokens"], 2000)
        self.assertEqual(stats["total_output_tokens"], 25)
        self.assertEqual(stats["total_cached_tokens"], 1600)
        self.assertAlmostEqual(stats["cache_hit_ratio"], 0.8)
        self.assertTrue(stats["cache_friendly"])

    def test_async_rate_limiter_enforces_18_rpm_spacing_with_simulated_clock(self) -> None:
        now = 100.0
        sleeps: list[float] = []
        call_times: list[float] = []

        def fake_clock() -> float:
            return now

        async def fake_sleep(seconds: float) -> None:
            nonlocal now
            sleeps.append(seconds)
            now += seconds

        # Direct unit check: rapid acquires sleep exact remaining min_interval; >min_interval sleeps 0.
        direct_limiter = AsyncRateLimiter(18.0, clock=fake_clock, sleep_fn=fake_sleep)

        async def _exercise_direct() -> tuple[float, float, float]:
            s1 = await direct_limiter.acquire()
            s2 = await direct_limiter.acquire()
            nonlocal now
            now += 4.0
            s3 = await direct_limiter.acquire()
            return s1, s2, s3

        s1, s2, s3 = asyncio.run(_exercise_direct())
        self.assertEqual(s1, 0.0)
        self.assertAlmostEqual(s2, 60.0 / 18.0)
        self.assertEqual(s3, 0.0)

        # End-to-end 3-turn check on LLMHarnessPlayer(max_rpm=18).
        now = 500.0
        sleeps.clear()

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            call_times.append(now)
            return _tool_response(info, "move:thunderbolt", "Rate-limited turn.")

        player = LLMHarnessPlayer(
            agent_name="llm-rpm-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            max_rpm=18.0,
            start_listening=False,
        )
        self.addCleanup(player.close)
        self.assertIsNotNone(player._rate_limiter)
        player._rate_limiter = AsyncRateLimiter(18.0, clock=fake_clock, sleep_fn=fake_sleep)

        for turn in (1, 2, 3):
            player.choose_move(_make_battle(battle_tag="battle-rpm-1", turn=turn))

        self.assertEqual(len(call_times), 3)
        self.assertGreaterEqual(call_times[1] - call_times[0], (60.0 / 18.0) - 1e-9)
        self.assertGreaterEqual(call_times[2] - call_times[1], (60.0 / 18.0) - 1e-9)
        self.assertEqual(len(sleeps), 2)
        self.assertEqual(player.get_usage_stats()["max_rpm"], 18.0)

    def test_rate_limit_429_retries_with_backoff_and_recovers_without_fallback(self) -> None:
        calls = 0
        backoff_waits: list[float] = []

        async def record_sleep(seconds: float) -> None:
            backoff_waits.append(seconds)

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ModelHTTPError.for_category(
                    ModelRateLimitError,
                    status_code=429,
                    model_name="google-gla:gemma-4-31b-it",
                    headers={"Retry-After": "7"},
                )
            if calls == 2:
                raise RuntimeError("429 Too Many Requests: quota spike")
            return _tool_response(info, "move:thunderbolt", "Recovered after 429 backoff.")

        player = LLMHarnessPlayer(
            agent_name="llm-429-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retries=1,
            max_rate_limit_retries=5,
            start_listening=False,
        )
        self.addCleanup(player.close)
        player._rate_limit_sleep = record_sleep
        player._jitter_fn = lambda _a, _b: 0.25

        with self.assertLogs("poke_harness.agents.llm_agent", level="WARNING") as logs:
            order = player.choose_move(_make_battle(battle_tag="battle-429-ok", turn=1))

        self.assertIsInstance(order, BattleOrder)
        self.assertEqual(calls, 3)
        self.assertEqual(backoff_waits, [7.25, 10.25])
        self.assertEqual(player.rate_limit_429_count, 2)
        self.assertEqual(player.rate_limit_fatal_count, 0)
        self.assertTrue(any("429-retry" in msg for msg in logs.output))

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 1)
        chosen_action, _, used_fallback, _, _ = rows[0]
        self.assertEqual(chosen_action, "move:thunderbolt")
        self.assertFalse(used_fallback)

        # Exhausting max_rate_limit_retries falls back gracefully and increments fatal count.
        exhaust_waits: list[float] = []

        async def record_exhaust_sleep(seconds: float) -> None:
            exhaust_waits.append(seconds)

        def always_429(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError.for_category(
                ModelRateLimitError,
                status_code=429,
                model_name="google-gla:gemma-4-31b-it",
            )

        exhaust_player = LLMHarnessPlayer(
            agent_name="llm-429-exhaust",
            metrics_store=self.store,
            model_name=FunctionModel(always_429),
            max_rate_limit_retries=2,
            api_retry_attempts=2,
            start_listening=False,
        )
        self.addCleanup(exhaust_player.close)
        exhaust_player._rate_limit_sleep = record_exhaust_sleep
        exhaust_player._jitter_fn = lambda _a, _b: 0.0

        with self.assertLogs("poke_harness.agents.llm_agent", level="WARNING"):
            exhaust_player.choose_move(_make_battle(battle_tag="battle-429-exhaust", turn=2))

        self.assertEqual(exhaust_waits, [5.0, 10.0])
        self.assertEqual(exhaust_player.rate_limit_429_count, 3)
        self.assertEqual(exhaust_player.rate_limit_fatal_count, 1)
        self.assertTrue(self._fetch_turns()[-1][2])

    def test_prompted_output_parses_plain_json_response_cleanly(self) -> None:
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart('{"action_id": "move:thunderbolt", "reasoning": "Clean KO."}')]
            )

        player = LLMHarnessPlayer(
            agent_name="llm-prompted-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            prompted_output=True,
            start_listening=False,
        )
        self.addCleanup(player.close)
        battle = _make_battle(battle_tag="battle-prompted-json", turn=1)
        order = player.choose_move(battle)
        self.assertIs(order.order, battle.available_moves[0])
        self.assertFalse(self._fetch_turns()[0][2])

    def test_benchmark_cli_parses_llm_rpm_and_max_concurrent(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "benchmark.py"
        spec = importlib.util.spec_from_file_location("benchmark_script_rpm", script_path)
        assert spec is not None and spec.loader is not None
        benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(benchmark)

        args = benchmark.parse_args(
            [
                "--model",
                "google-gla:gemma-4-31b-it",
                "--opponent",
                "nn:models/nn_v5_tiny.pt",
                "--games",
                "3",
                "--llm-rpm",
                "18",
                "--max-concurrent",
                "1",
            ]
        )
        self.assertEqual(args.llm_rpm, 18.0)
        self.assertEqual(args.max_concurrent, 1)

        with self.assertRaises(SystemExit):
            benchmark.parse_args(["--model", "google-gla:gemma-4-31b-it", "--llm-rpm", "0"])
        with self.assertRaises(SystemExit):
            benchmark.parse_args(["--model", "google-gla:gemma-4-31b-it", "--max-concurrent", "0"])

        agent = benchmark.build_agent(
            "test",
            agent_name="gemma-test",
            metrics_store=self.store,
            opponent_name="nn:nn_v5_tiny.pt",
            battle_format="gen1randombattle",
            server_configuration=benchmark.LocalhostServerConfiguration,
            max_rpm=18.0,
            start_listening=False,
        )
        self.addCleanup(agent.close)
        assert isinstance(agent, LLMHarnessPlayer)
        self.assertEqual(agent.max_rpm, 18.0)
        assert agent._rate_limiter is not None
        self.assertAlmostEqual(agent._rate_limiter.min_interval, 60.0 / 18.0)

        args_retries = benchmark.parse_args(
            ["--model", "google:gemma-4-31b-it", "--llm-api-retries", "8"]
        )
        self.assertEqual(args_retries.llm_api_retries, 8)
        with self.assertRaises(SystemExit):
            benchmark.parse_args(["--model", "google:gemma-4-31b-it", "--llm-api-retries", "-1"])

    def test_transient_503_exponential_backoff_and_gemma_prefix_normalization(self) -> None:
        calls = 0

        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RuntimeError("503 UNAVAILABLE")
            return _tool_response(info, "move:thunderbolt", "Recovered after 503 backoff.")

        player = LLMHarnessPlayer(
            agent_name="llm-503-backoff-test",
            metrics_store=self.store,
            model_name=FunctionModel(fn),
            retry_wait_seconds=1.5,
            api_retry_attempts=3,
            start_listening=False,
        )
        self.addCleanup(player.close)

        with (
            patch("poke_harness.agents.llm_agent.time.sleep") as mock_sleep,
            self.assertLogs("poke_harness.agents.llm_agent", level="WARNING"),
        ):
            order = player.choose_move(_make_battle(battle_tag="battle-503-exp", turn=1))

        self.assertIsInstance(order, BattleOrder)
        self.assertEqual(calls, 3)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.5, 3.0])
        self.assertFalse(self._fetch_turns()[0][2])

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-dummy-key"}):
            gemma_player = LLMHarnessPlayer(
                agent_name="gemma-prefix-test",
                metrics_store=self.store,
                model_name="google-gla:gemma-4-31b-it",
                start_listening=False,
            )
            self.addCleanup(gemma_player.close)
        self.assertEqual(gemma_player.model_name, "google:gemma-4-31b-it")

    def test_nvidia_nim_provider_resolution_and_secret_masking(self) -> None:
        from pydantic_ai.models.openai import OpenAIChatModel

        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                LLMHarnessPlayer(
                    agent_name="nim-missing-key",
                    metrics_store=self.store,
                    model_name="nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b",
                    start_listening=False,
                )

        with patch.dict(
            "os.environ",
            {"NVIDIA_API_KEY": "nvapi-secret-value", "GROQ_API_KEY": "gsk_secret_value"},
            clear=True,
        ):
            nim_player = LLMHarnessPlayer(
                agent_name="nim-test",
                metrics_store=self.store,
                model_name="nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b",
                start_listening=False,
            )
            self.addCleanup(nim_player.close)
            self.assertIsInstance(nim_player.agent.model, OpenAIChatModel)
            self.assertEqual(
                nim_player.agent.model.model_name,
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
            )
            self.assertEqual(
                nim_player.agent.model.base_url.rstrip("/"),
                "https://integrate.api.nvidia.com/v1",
            )
            self.assertEqual(
                (nim_player.agent.model_settings or {}).get("extra_body"),
                {"chat_template_kwargs": {"enable_thinking": False}},
            )

            sanitized = _sanitize_error(
                RuntimeError("boom nvapi-secret-value and gsk_secret_value failed")
            )
            self.assertNotIn("nvapi-secret-value", sanitized)
            self.assertNotIn("gsk_secret_value", sanitized)
            self.assertIn("***", sanitized)

    def test_zai_provider_resolution_and_secret_masking(self) -> None:
        from pydantic_ai.models.openai import OpenAIChatModel

        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                LLMHarnessPlayer(
                    agent_name="zai-missing-key",
                    metrics_store=self.store,
                    model_name="zai:glm-4.5-flash",
                    start_listening=False,
                )

        with patch.dict(
            "os.environ",
            {"ZAI_API_KEY": "zai-secret-value", "CEREBRAS_API_KEY": "csk-secret-value"},
            clear=True,
        ):
            zai_player = LLMHarnessPlayer(
                agent_name="zai-test",
                metrics_store=self.store,
                model_name="zai:glm-4.5-flash",
                start_listening=False,
            )
            self.addCleanup(zai_player.close)
            self.assertIsInstance(zai_player.agent.model, OpenAIChatModel)
            self.assertEqual(zai_player.agent.model.model_name, "glm-4.5-flash")
            self.assertTrue(
                zai_player.agent.model.base_url.rstrip("/").endswith("/api/paas/v4")
            )
            self.assertEqual(
                (zai_player.agent.model_settings or {}).get("extra_body"),
                {"thinking": {"type": "disabled"}},
            )

            sanitized = _sanitize_error(
                RuntimeError("boom zai-secret-value and csk-secret-value failed")
            )
            self.assertNotIn("zai-secret-value", sanitized)
            self.assertNotIn("csk-secret-value", sanitized)
            self.assertIn("***", sanitized)

    def test_fair_play_parity_upgrades_schema_calculator_history_beliefs_and_bench(self) -> None:
        self.assertEqual(HARNESS_VERSION, "gen1-bench-2.0")
        self.assertGreaterEqual(estimate_token_count(CACHE_FRIENDLY_SYSTEM_PROMPT), 2048)

        # 1. TurnDecision schema places `reasoning` strictly BEFORE `action_id`.
        field_order = list(TurnDecision.model_fields.keys())
        self.assertEqual(field_order, ["reasoning", "action_id"])
        schema_prop_order = list(TurnDecision.model_json_schema()["properties"].keys())
        self.assertEqual(schema_prop_order, ["reasoning", "action_id"])

        # 2. Multi-turn battle with BattleHistoryTracker checking calculator, clauses, Bayesian threats & bench matchups.
        tracker = BattleHistoryTracker()
        tag = "battle-parity-check"

        pikachu = _make_pokemon(
            "pikachu",
            move_ids=["thunderbolt", "slash", "thunderwave"],
            hp="100/100",
            active=True,
        )
        pikachu._level = 80
        starmie_bench = _make_pokemon(
            "starmie",
            move_ids=["surf", "psychic"],
            hp="100/100",
        )
        starmie_bench._level = 74

        opp_gyarados = _make_pokemon(
            "gyarados",
            move_ids=["hyperbeam"],
            hp="100/100",
            active=True,
        )
        opp_gyarados._level = 74
        opp_snorlax = _make_pokemon("snorlax", move_ids=["bodyslam"], hp="100/100")
        opp_snorlax._status = Status.SLP
        opp_lapras = _make_pokemon("lapras", move_ids=["blizzard"], hp="100/100")
        opp_lapras._status = Status.FRZ

        battle_t1 = SimpleNamespace(
            battle_tag=tag,
            turn=1,
            active_pokemon=pikachu,
            opponent_active_pokemon=opp_gyarados,
            available_moves=[
                pikachu._moves["thunderbolt"],
                pikachu._moves["slash"],
                pikachu._moves["thunderwave"],
            ],
            available_switches=[starmie_bench],
            team={"p1: Pikachu": pikachu, "p1: Starmie": starmie_bench},
            opponent_team={
                "p2: Gyarados": opp_gyarados,
                "p2: Snorlax": opp_snorlax,
                "p2: Lapras": opp_lapras,
            },
            force_switch=False,
            won=None,
            finished=False,
            opponent_username="fair-opponent",
            max_team_size=6,
        )
        extract_battle_state(battle_t1, tracker=tracker)

        # Advance to turn 2: opponent attacked Pikachu with Hyper Beam without KOing -> must recharge!
        # Also paralyze Pikachu -> 0.25x Speed so Gyarados now moves first!
        pikachu.set_hp("45/100")
        pikachu._status = Status.PAR
        opp_gyarados.set_hp("50/100")
        opp_gyarados._moves["hyperbeam"]._is_last_used = True
        opp_gyarados._moves["hyperbeam"]._current_pp -= 1
        battle_t1.turn = 2

        # Hypothetical opp_battle with hidden sets MUST be ignored cleanly.
        battle_t1.opp_battle = SimpleNamespace(
            active_pokemon=_make_pokemon("gyarados", move_ids=["splash", "tackle"], active=True)
        )
        serialized_a = serialize_state_for_llm(extract_battle_state(battle_t1, tracker=tracker))

        battle_t1.opp_battle = SimpleNamespace(
            active_pokemon=_make_pokemon("gyarados", move_ids=["earthquake", "hydropump"], active=True)
        )
        serialized_b = serialize_state_for_llm(extract_battle_state(battle_t1, tracker=tracker))
        self.assertEqual(serialized_a, serialized_b)
        self.assertNotIn("splash", serialized_a)

        payload = json.loads(serialized_a)

        # Speed order with Gen 1 0.25x paralysis + crit rate (BaseSpeed / 512)
        self.assertIn("my_effective_speed", payload)
        self.assertIn("opp_effective_speed", payload)
        self.assertLess(payload["my_effective_speed"], payload["opp_effective_speed"])
        self.assertEqual(payload["moves_first"], "opponent")
        self.assertAlmostEqual(payload["outspeeds"], 0.0)
        self.assertGreater(payload["my_crit_rate_pct"], 0.0)
        self.assertGreater(payload["opp_crit_rate_pct"], 0.0)

        # Per-move damage %, KO label & 8x high-crit rate
        moves_by_id = {m["id"]: m for m in payload["my_moves"]}
        tbolt = moves_by_id["thunderbolt"]
        self.assertEqual(tbolt["ko_label"], "OHKO")
        self.assertGreaterEqual(tbolt["expected_damage_pct"], 50.0)
        self.assertEqual(tbolt["type_multiplier"], 4.0)
        slash_move = moves_by_id["slash"]
        self.assertAlmostEqual(slash_move["crit_rate_pct"], 99.6)
        self.assertEqual(moves_by_id["thunderwave"]["crit_rate_pct"], 0.0)

        # Clauses & 4-turn short history
        self.assertTrue(payload["sleep_clause_active"])
        self.assertTrue(payload["freeze_clause_active"])
        self.assertTrue(payload["opp_must_recharge"])
        self.assertIn("my_sleep_turns", payload)
        self.assertIn("opp_sleep_turns", payload)
        self.assertIsInstance(payload["recent_history"], list)
        self.assertEqual(len(payload["recent_history"]), 1)
        self.assertEqual(payload["recent_history"][0]["turns_ago"], 1)
        self.assertGreater(payload["recent_history"][0]["opp_dmg_pct"], 0.0)

        # Bayesian threat probabilities alongside /randbats tooltip on opponent_active & opponent_bench
        opp_act = payload["opponent_active"]
        for key in (
            "revealed_moves",
            "possible_unrevealed_moves",
            "slots_remaining",
            "prob_sleep",
            "prob_para",
            "prob_explosion",
            "prob_recovery",
            "prob_setup",
            "prob_freeze_ice",
            "expected_unrevealed_max_dmg",
        ):
            self.assertIn(key, opp_act)

        snorlax_bench = [m for m in payload["opponent_bench"] if m["species"] == "snorlax"][0]
        self.assertIn("prob_explosion", snorlax_bench)
        self.assertIn("prob_para", snorlax_bench)

        # Living my_bench speed/type/pivot matchup fields
        self.assertEqual(len(payload["my_bench"]), 1)
        starmie_payload = payload["my_bench"][0]
        self.assertEqual(starmie_payload["species"], "starmie")
        self.assertIn(starmie_payload["speed_vs_opp_active"], {"faster", "slower", "tie"})
        self.assertIn(starmie_payload["type_matchup"], {"favorable", "neutral", "unfavorable"})
        self.assertIn("opp_expected_damage_vs_bench", starmie_payload)
        self.assertIn("bench_max_expected_damage_vs_opp", starmie_payload)
        self.assertIn("bench_is_safe_pivot", starmie_payload)

    def test_per_model_thinking_and_max_tokens_settings_resolution(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "NVIDIA_API_KEY": "nvapi-dummy",
                "ZAI_API_KEY": "zai-dummy",
                "OPENROUTER_API_KEY": "or-dummy",
            },
            clear=True,
        ):
            nim_think = LLMHarnessPlayer(
                agent_name="nim-think",
                metrics_store=self.store,
                model_name="nvidia:minimaxai/minimax-m3.1-flash",
                thinking="enabled",
                max_tokens=768,
                start_listening=False,
            )
            self.addCleanup(nim_think.close)
            self.assertEqual((nim_think.agent.model_settings or {}).get("max_tokens"), 768)
            self.assertIsNone((nim_think.agent.model_settings or {}).get("extra_body"))

            nim_none = LLMHarnessPlayer(
                agent_name="nim-none",
                metrics_store=self.store,
                model_name="nvidia:poolside/laguna-xs-2.1",
                thinking="none",
                max_tokens=384,
                prompted_output=True,
                start_listening=False,
            )
            self.addCleanup(nim_none.close)
            self.assertEqual((nim_none.agent.model_settings or {}).get("max_tokens"), 384)
            self.assertIsNone((nim_none.agent.model_settings or {}).get("extra_body"))

            or_player = LLMHarnessPlayer(
                agent_name="or-test",
                metrics_store=self.store,
                model_name="openrouter:google/gemini-2.5-flash",
                max_tokens=512,
                start_listening=False,
            )
            self.addCleanup(or_player.close)
            self.assertEqual(or_player.agent.model.model_name, "google/gemini-2.5-flash")
            self.assertEqual((or_player.agent.model_settings or {}).get("max_tokens"), 512)
