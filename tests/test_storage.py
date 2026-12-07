"""Tests for DuckDB MetricsStore persistence."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from poke_harness.core.storage import MetricsStore


class TestMetricsStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MetricsStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_tables_created_with_expected_columns(self) -> None:
        conn = self.store._require_conn()
        battles_cols = [row[1] for row in conn.execute("PRAGMA table_info('battles')").fetchall()]
        turns_cols = [row[1] for row in conn.execute("PRAGMA table_info('turns')").fetchall()]

        self.assertEqual(
            battles_cols,
            [
                "battle_id",
                "agent_name",
                "opponent_name",
                "won",
                "total_turns",
                "my_remaining_pokemon",
                "opponent_remaining_pokemon",
                "started_at",
                "finished_at",
            ],
        )
        self.assertEqual(
            turns_cols,
            [
                "battle_id",
                "turn_number",
                "agent_name",
                "chosen_action",
                "latency_ms",
                "retries",
                "used_fallback",
                "input_tokens",
                "output_tokens",
            ],
        )

    def test_parent_directory_created_for_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "dir" / "metrics.duckdb"
            self.assertFalse(db_path.parent.exists())
            with MetricsStore(db_path) as file_store:
                self.assertTrue(db_path.parent.exists())
                self.assertTrue(db_path.exists())
                file_store.log_turn("b1", 1, "agent_a", "move thunderbolt")

    def test_log_turn_inserts_all_fields(self) -> None:
        self.store.log_turn(
            battle_id="battle-1",
            turn_number=3,
            agent_name="agent_a",
            chosen_action="switch garchomp",
            latency_ms=125.5,
            retries=2,
            used_fallback=True,
            input_tokens=450,
            output_tokens=32,
        )
        row = self.store._require_conn().execute(
            "SELECT * FROM turns WHERE battle_id = ?", ["battle-1"]
        ).fetchone()
        self.assertEqual(
            row,
            ("battle-1", 3, "agent_a", "switch garchomp", 125.5, 2, True, 450, 32),
        )

    def test_log_battle_inserts_and_replaces_without_duplicate(self) -> None:
        tz_plus_2 = timezone(timedelta(hours=2))
        started = datetime(2026, 12, 6, 12, 0, 0, tzinfo=tz_plus_2)
        finished = datetime(2026, 12, 6, 12, 5, 0, tzinfo=tz_plus_2)

        self.store.log_battle(
            battle_id="battle-42",
            agent_name="agent_a",
            opponent_name="random_bot",
            won=False,
            total_turns=10,
            my_remaining_pokemon=0,
            opponent_remaining_pokemon=3,
            started_at=started,
            finished_at=finished,
        )
        # Replace same battle_id with updated outcome
        self.store.log_battle(
            battle_id="battle-42",
            agent_name="agent_a",
            opponent_name="random_bot",
            won=True,
            total_turns=12,
            my_remaining_pokemon=4,
            opponent_remaining_pokemon=0,
            started_at=started,
            finished_at=finished,
        )

        rows = self.store._require_conn().execute(
            "SELECT battle_id, won, total_turns, my_remaining_pokemon, opponent_remaining_pokemon, started_at, finished_at "
            "FROM battles WHERE battle_id = ?",
            ["battle-42"],
        ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0],
            (
                "battle-42",
                True,
                12,
                4,
                0,
                datetime(2026, 12, 6, 10, 0, 0),
                datetime(2026, 12, 6, 10, 5, 0),
            ),
        )

    def test_get_agent_summary_unequal_turns_no_join_bias_and_ignores_other_agents(self) -> None:
        # Battle 1: win with 1 turn (+2 remaining diff)
        self.store.log_battle("b1", "agent_a", "opp", True, 1, 3, 1)
        self.store.log_turn("b1", 1, "agent_a", "move 1", latency_ms=100.0, used_fallback=False)

        # Battle 2: loss with 4 turns (-3 remaining diff)
        # If joined directly, win_rate would be 1/5 = 0.2 instead of 1/2 = 0.5
        self.store.log_battle("b2", "agent_a", "opp", False, 4, 0, 3)
        self.store.log_turn("b2", 1, "agent_a", "move 1", latency_ms=200.0, used_fallback=True)
        self.store.log_turn("b2", 2, "agent_a", "move 2", latency_ms=300.0, used_fallback=False)
        self.store.log_turn("b2", 3, "agent_a", "move 3", latency_ms=400.0, used_fallback=True)
        self.store.log_turn("b2", 4, "agent_a", "move 4", latency_ms=500.0, used_fallback=False)

        # Another agent's rows should be completely ignored
        self.store.log_battle("b3", "other_agent", "opp", True, 2, 6, 0)
        self.store.log_turn("b3", 1, "other_agent", "move 1", latency_ms=9999.0, used_fallback=True)

        summary = self.store.get_agent_summary("agent_a")
        self.assertEqual(summary["agent_name"], "agent_a")
        self.assertEqual(summary["total_battles"], 2)
        self.assertEqual(summary["wins"], 1)
        self.assertAlmostEqual(summary["win_rate"], 0.5)
        self.assertAlmostEqual(summary["avg_remaining_diff"], -0.5)
        self.assertEqual(summary["total_turns"], 5)
        self.assertAlmostEqual(summary["avg_latency_ms"], 300.0)
        self.assertEqual(summary["total_fallbacks"], 2)

    def test_get_agent_summary_unknown_agent_returns_zeroes(self) -> None:
        summary = self.store.get_agent_summary("nonexistent_agent")
        self.assertEqual(
            summary,
            {
                "agent_name": "nonexistent_agent",
                "total_battles": 0,
                "wins": 0,
                "win_rate": 0.0,
                "avg_remaining_diff": 0.0,
                "total_turns": 0,
                "avg_latency_ms": 0.0,
                "total_fallbacks": 0,
            },
        )

    def test_context_manager_and_idempotent_close(self) -> None:
        with MetricsStore(":memory:") as ctx_store:
            ctx_store.log_turn("b-ctx", 1, "agent_ctx", "move tackle")
            summary = ctx_store.get_agent_summary("agent_ctx")
            self.assertEqual(summary["total_turns"], 1)

        # Connection is closed after exiting context; second close is a no-op
        ctx_store.close()
        with self.assertRaises(RuntimeError):
            ctx_store.get_agent_summary("agent_ctx")

    def test_get_leaderboard_aggregation_tiebreak_filtering_and_no_turns(self) -> None:
        # agent_alpha vs heuristic: 1 win (1 turn), 1 loss (4 turns) -> win_rate=0.5, avg_remaining_diff=(-2+3)/2=+0.5
        self.store.log_battle("a-h-1", "agent_alpha", "heuristic", True, 1, 4, 1)  # diff = +3
        self.store.log_turn("a-h-1", 1, "agent_alpha", "move 1", latency_ms=100.0, used_fallback=False, input_tokens=100, output_tokens=20)
        self.store.log_battle("a-h-2", "agent_alpha", "heuristic", False, 4, 0, 2)  # diff = -2
        self.store.log_turn("a-h-2", 1, "agent_alpha", "move 1", latency_ms=200.0, used_fallback=True, input_tokens=150, output_tokens=30)
        self.store.log_turn("a-h-2", 2, "agent_alpha", "move 2", latency_ms=300.0, used_fallback=False, input_tokens=200, output_tokens=40)
        self.store.log_turn("a-h-2", 3, "agent_alpha", "move 3", latency_ms=400.0, used_fallback=True, input_tokens=250, output_tokens=50)
        self.store.log_turn("a-h-2", 4, "agent_alpha", "move 4", latency_ms=500.0, used_fallback=False, input_tokens=300, output_tokens=60)

        # agent_beta vs heuristic: same win_rate=0.5, higher avg_remaining_diff=+1.0 -> should rank above agent_alpha
        self.store.log_battle("b-h-1", "agent_beta", "heuristic", True, 1, 5, 1)  # diff = +4
        self.store.log_turn("b-h-1", 1, "agent_beta", "move 1", latency_ms=50.0, used_fallback=False, input_tokens=80, output_tokens=20)
        self.store.log_battle("b-h-2", "agent_beta", "heuristic", False, 1, 0, 2)  # diff = -2
        self.store.log_turn("b-h-2", 1, "agent_beta", "move 2", latency_ms=150.0, used_fallback=False, input_tokens=120, output_tokens=30)

        # agent_gamma vs random: 1 win, 0 logged turns -> win_rate=1.0, 0.0 turn metrics
        self.store.log_battle("g-r-1", "agent_gamma", "random", True, 0, 6, 0)

        all_rows = self.store.get_leaderboard()
        self.assertEqual(
            [(r["agent_name"], r["opponent_name"]) for r in all_rows],
            [
                ("agent_gamma", "random"),
                ("agent_beta", "heuristic"),
                ("agent_alpha", "heuristic"),
            ],
        )

        gamma_row = all_rows[0]
        self.assertEqual(gamma_row["total_battles"], 1)
        self.assertEqual(gamma_row["wins"], 1)
        self.assertAlmostEqual(gamma_row["win_rate"], 1.0)
        self.assertAlmostEqual(gamma_row["avg_remaining_diff"], 6.0)
        self.assertAlmostEqual(gamma_row["avg_latency_ms"], 0.0)
        self.assertAlmostEqual(gamma_row["avg_tokens_per_turn"], 0.0)
        self.assertEqual(gamma_row["total_fallbacks"], 0)

        heuristic_rows = self.store.get_leaderboard(opponent_name="heuristic")
        self.assertEqual(len(heuristic_rows), 2)
        self.assertEqual(heuristic_rows[0]["agent_name"], "agent_beta")
        self.assertEqual(heuristic_rows[1]["agent_name"], "agent_alpha")

        alpha = heuristic_rows[1]
        self.assertEqual(alpha["total_battles"], 2)
        self.assertEqual(alpha["wins"], 1)
        self.assertAlmostEqual(alpha["win_rate"], 0.5)
        self.assertAlmostEqual(alpha["avg_remaining_diff"], 0.5)
        self.assertAlmostEqual(alpha["avg_latency_ms"], 300.0)
        # (120 + 180 + 240 + 300 + 360) / 5 = 240.0
        self.assertAlmostEqual(alpha["avg_tokens_per_turn"], 240.0)
        self.assertEqual(alpha["total_fallbacks"], 2)

        self.assertEqual(self.store.get_leaderboard(opponent_name="nonexistent"), [])
