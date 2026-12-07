from __future__ import annotations

import unittest
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from poke_env.battle import Move, Pokemon
from poke_env.player.battle_order import BattleOrder

from poke_harness.core.actions import get_legal_action_ids
from poke_harness.core.harness import (
    AgentDecision,
    HarnessPlayer,
    RandomHarnessPlayer,
)
from poke_harness.core.state import BattleState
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
    battle_tag: str = "battle-gen1randombattle-1",
    turn: int = 3,
    force_switch: bool = False,
    won: bool | None = None,
    opponent_username: str | None = "opponent-bot",
    max_team_size: int = 6,
) -> Any:
    pikachu = _make_pokemon(
        "pikachu",
        move_ids=["thunderbolt", "thunderwave"],
        hp="80/100",
        active=True,
    )
    snorlax = _make_pokemon("snorlax", move_ids=["bodyslam"], hp="100/100")
    starmie = _make_pokemon("starmie", move_ids=["psychic"], hp="0 fnt")

    opp_active = _make_pokemon("gyarados", hp="50/100", active=True)
    opp_fainted_1 = _make_pokemon("gengar", hp="0 fnt")
    opp_fainted_2 = _make_pokemon("alakazam", hp="0 fnt")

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
            "p1: Starmie": starmie,
        },
        opponent_team={
            "p2: Gyarados": opp_active,
            "p2: Gengar": opp_fainted_1,
            "p2: Alakazam": opp_fainted_2,
        },
        force_switch=force_switch,
        won=won,
        opponent_username=opponent_username,
        max_team_size=max_team_size,
    )


class _StubHarnessPlayer(HarnessPlayer):
    def __init__(
        self,
        decision_or_exc: AgentDecision | Exception,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._decision_or_exc = decision_or_exc

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        if isinstance(self._decision_or_exc, Exception):
            raise self._decision_or_exc
        return self._decision_or_exc


class TestHarnessPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MetricsStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_choose_move_normal_flow_logs_turn_and_returns_order(self) -> None:
        battle = _make_battle(battle_tag="battle-normal-1", turn=4)
        player = _StubHarnessPlayer(
            AgentDecision(
                action_id="move:thunderbolt",
                retries=1,
                used_fallback=False,
                input_tokens=120,
                output_tokens=18,
            ),
            agent_name="llm-agent",
            metrics_store=self.store,
            start_listening=False,
        )

        order = player.choose_move(battle)
        self.assertIsInstance(order, BattleOrder)
        self.assertIs(order.order, battle.available_moves[0])

        rows = self.store._require_conn().execute(
            """
            SELECT
                battle_id,
                turn_number,
                agent_name,
                chosen_action,
                latency_ms,
                retries,
                used_fallback,
                input_tokens,
                output_tokens
            FROM turns
            """
        ).fetchall()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row[0], "battle-normal-1")
        self.assertEqual(row[1], 4)
        self.assertEqual(row[2], "llm-agent")
        self.assertEqual(row[3], "move:thunderbolt")
        self.assertGreaterEqual(row[4], 0.0)
        self.assertEqual(row[5], 1)
        self.assertFalse(row[6])
        self.assertEqual(row[7], 120)
        self.assertEqual(row[8], 18)

    def test_choose_move_fallbacks_on_illegal_none_and_exception(self) -> None:
        cases: list[tuple[str, AgentDecision | Exception]] = [
            (
                "illegal",
                AgentDecision(
                    action_id="move:illegal",
                    retries=2,
                    input_tokens=50,
                    output_tokens=10,
                ),
            ),
            ("none", AgentDecision(action_id=None)),
            ("exception", RuntimeError("LLM failure")),
        ]

        for label, decision_or_exc in cases:
            with self.subTest(case=label):
                battle = _make_battle(battle_tag=f"battle-fb-{label}", turn=2)
                legal_ids = get_legal_action_ids(battle)
                player = _StubHarnessPlayer(
                    decision_or_exc,
                    agent_name=f"agent-{label}",
                    metrics_store=self.store,
                    start_listening=False,
                )

                order = player.choose_move(battle)
                self.assertIsInstance(order, BattleOrder)

                row = self.store._require_conn().execute(
                    """
                    SELECT chosen_action, used_fallback
                    FROM turns
                    WHERE battle_id = ?
                    """,
                    [f"battle-fb-{label}"],
                ).fetchone()
                self.assertIsNotNone(row)
                assert row is not None
                self.assertIn(row[0], legal_ids)
                self.assertTrue(row[1])

    def test_choose_move_empty_legal_ids_uses_choose_random_move(self) -> None:
        battle = _make_battle(battle_tag="battle-empty-legal", turn=1)
        battle.available_moves = []
        battle.available_switches = []
        sentinel_order = HarnessPlayer.create_order(Move("struggle", gen=1))

        player = _StubHarnessPlayer(
            AgentDecision(action_id="move:thunderbolt"),
            agent_name="empty-legal-agent",
            metrics_store=self.store,
            start_listening=False,
        )

        with patch.object(
            HarnessPlayer, "choose_random_move", return_value=sentinel_order
        ) as mock_random:
            order = player.choose_move(battle)

        mock_random.assert_called_once_with(battle)
        self.assertIs(order, sentinel_order)
        row = self.store._require_conn().execute(
            "SELECT chosen_action, used_fallback FROM turns WHERE battle_id = ?",
            ["battle-empty-legal"],
        ).fetchone()
        self.assertEqual(row, ("fallback:random", True))

    def test_battle_finished_callback_logs_battle_and_summary(self) -> None:
        battle = _make_battle(
            battle_tag="battle-fin-1",
            turn=12,
            won=True,
            opponent_username="rival-bot",
            max_team_size=6,
        )
        player = _StubHarnessPlayer(
            AgentDecision(action_id="move:thunderbolt"),
            agent_name="fin-agent",
            metrics_store=self.store,
            start_listening=False,
        )

        # Simulate a turn so _battle_started_at is populated.
        player.choose_move(battle)
        self.assertIn("battle-fin-1", player._battle_started_at)

        player._battle_finished_callback(battle)
        self.assertNotIn("battle-fin-1", player._battle_started_at)

        row = self.store._require_conn().execute(
            """
            SELECT
                battle_id,
                agent_name,
                opponent_name,
                won,
                total_turns,
                my_remaining_pokemon,
                opponent_remaining_pokemon,
                started_at,
                finished_at
            FROM battles
            WHERE battle_id = ?
            """,
            ["battle-fin-1"],
        ).fetchone()
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row[0], "battle-fin-1")
        self.assertEqual(row[1], "fin-agent")
        self.assertEqual(row[2], "rival-bot")
        self.assertTrue(row[3])
        self.assertEqual(row[4], 12)
        # 3 team pokemon: pikachu (alive), snorlax (alive), starmie (fainted) -> 2
        self.assertEqual(row[5], 2)
        # 6 max_team_size, 3 revealed opponent pokemon with 2 fainted -> 6 - 2 = 4
        self.assertEqual(row[6], 4)
        self.assertIsInstance(row[7], datetime)
        self.assertIsInstance(row[8], datetime)
        self.assertLessEqual(row[7], row[8])

        summary = self.store.get_agent_summary("fin-agent")
        self.assertEqual(summary["total_battles"], 1)
        self.assertEqual(summary["wins"], 1)
        self.assertEqual(summary["win_rate"], 1.0)
        self.assertEqual(summary["avg_remaining_diff"], -2.0)
        self.assertEqual(summary["total_turns"], 1)
        self.assertEqual(summary["total_fallbacks"], 0)

    def test_random_harness_player_normal_and_force_switch(self) -> None:
        player = RandomHarnessPlayer(
            agent_name="random-harness",
            metrics_store=self.store,
            start_listening=False,
        )

        normal_battle = _make_battle(
            battle_tag="battle-rand-1", turn=1, force_switch=False
        )
        normal_legal = get_legal_action_ids(normal_battle)
        normal_order = player.choose_move(normal_battle)
        self.assertIsInstance(normal_order, BattleOrder)

        force_battle = _make_battle(
            battle_tag="battle-rand-1", turn=2, force_switch=True
        )
        force_order = player.choose_move(force_battle)
        self.assertIsInstance(force_order, BattleOrder)
        self.assertIs(force_order.order, force_battle.available_switches[0])

        rows = self.store._require_conn().execute(
            """
            SELECT turn_number, chosen_action, used_fallback
            FROM turns
            WHERE battle_id = 'battle-rand-1'
            ORDER BY turn_number ASC
            """
        ).fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], 1)
        self.assertIn(rows[0][1], normal_legal)
        self.assertFalse(rows[0][2])
        self.assertEqual(rows[1], (2, "switch:snorlax", False))

    def test_opponent_name_override_and_fallback(self) -> None:
        battle_override = _make_battle(
            battle_tag="battle-opp-override",
            won=True,
            opponent_username="SimpleHeuristics 1",
        )
        player_override = _StubHarnessPlayer(
            AgentDecision(action_id="move:thunderbolt"),
            agent_name="agent-override",
            metrics_store=self.store,
            opponent_name="heuristic",
            start_listening=False,
        )
        player_override._battle_finished_callback(battle_override)

        battle_default = _make_battle(
            battle_tag="battle-opp-default",
            won=False,
            opponent_username="SimpleHeuristics 2",
        )
        player_default = _StubHarnessPlayer(
            AgentDecision(action_id="move:thunderbolt"),
            agent_name="agent-default",
            metrics_store=self.store,
            start_listening=False,
        )
        player_default._battle_finished_callback(battle_default)

        rows = self.store._require_conn().execute(
            "SELECT battle_id, opponent_name FROM battles ORDER BY battle_id ASC"
        ).fetchall()
        self.assertEqual(
            rows,
            [
                ("battle-opp-default", "SimpleHeuristics 2"),
                ("battle-opp-override", "heuristic"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
