"""Unit tests for scripts/elo_tournament.py (offline, no Showdown required)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.elo_tournament import (
    bootstrap_bradley_terry_elo,
    build_tournament_results,
    fit_bradley_terry_elo,
    format_elo_report,
    parse_args,
    resolve_agent_names,
    resolve_anchor_index,
)


class TestBradleyTerryElo(unittest.TestCase):
    """Tests for Bradley-Terry MLE fitting and parametric bootstrap CIs."""

    def test_exact_two_agent_calibration(self) -> None:
        wins = np.array([[0.0, 25.0], [75.0, 0.0]])
        games = np.array([[0.0, 100.0], [100.0, 0.0]])

        elo = fit_bradley_terry_elo(wins, games, anchor_idx=0, anchor_elo=1500.0)
        expected = 1500.0 + 400.0 * math.log10(3.0)

        self.assertEqual(elo[0], 1500.0)
        self.assertAlmostEqual(elo[1], expected, delta=1.5)

    def test_transitivity_across_four_agents(self) -> None:
        # True strengths: A (3) > B (2) > C (1) > D (0)
        probs = np.array(
            [
                [0.0, 0.65, 0.80, 0.92],
                [0.35, 0.0, 0.70, 0.85],
                [0.20, 0.30, 0.0, 0.75],
                [0.08, 0.15, 0.25, 0.0],
            ]
        )
        games = np.full((4, 4), 100.0)
        np.fill_diagonal(games, 0.0)
        wins = probs * games

        elo = fit_bradley_terry_elo(wins, games, anchor_idx=2, anchor_elo=1500.0)
        self.assertEqual(elo[2], 1500.0)
        self.assertGreater(elo[0], elo[1])
        self.assertGreater(elo[1], elo[2])
        self.assertGreater(elo[2], elo[3])

    def test_zero_win_sweep_produces_finite_elo(self) -> None:
        # Agent 0 wins 0/300 against all others (100-0 sweeps)
        wins = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [100.0, 0.0, 40.0, 30.0],
                [100.0, 60.0, 0.0, 40.0],
                [100.0, 70.0, 60.0, 0.0],
            ]
        )
        games = np.full((4, 4), 100.0)
        np.fill_diagonal(games, 0.0)

        elo = fit_bradley_terry_elo(wins, games, anchor_idx=1, anchor_elo=1500.0)
        self.assertTrue(np.all(np.isfinite(elo)))
        self.assertEqual(elo[1], 1500.0)
        self.assertLess(elo[0], elo[1])
        self.assertGreater(elo[3], elo[2])
        self.assertGreater(elo[2], elo[1])

    def test_bootstrap_ci_ordering_and_sample_size_tightness(self) -> None:
        wins_100 = np.array(
            [
                [0.0, 30.0, 20.0],
                [70.0, 0.0, 40.0],
                [80.0, 60.0, 0.0],
            ]
        )
        games_100 = np.full((3, 3), 100.0)
        np.fill_diagonal(games_100, 0.0)

        elo = fit_bradley_terry_elo(wins_100, games_100, anchor_idx=0, anchor_elo=1500.0)
        ci_low_100, ci_high_100 = bootstrap_bradley_terry_elo(
            wins_100,
            games_100,
            anchor_idx=0,
            anchor_elo=1500.0,
            n_bootstrap=400,
            seed=42,
        )

        self.assertEqual(ci_low_100[0], 1500.0)
        self.assertEqual(ci_high_100[0], 1500.0)
        for i in range(3):
            self.assertLessEqual(ci_low_100[i], elo[i])
            self.assertLessEqual(elo[i], ci_high_100[i])

        # 5x more games should yield strictly tighter CIs for non-anchor agents
        wins_500 = wins_100 * 5.0
        games_500 = games_100 * 5.0
        ci_low_500, ci_high_500 = bootstrap_bradley_terry_elo(
            wins_500,
            games_500,
            anchor_idx=0,
            anchor_elo=1500.0,
            n_bootstrap=400,
            seed=42,
        )
        for i in (1, 2):
            width_100 = ci_high_100[i] - ci_low_100[i]
            width_500 = ci_high_500[i] - ci_low_500[i]
            self.assertLess(width_500, width_100)


class TestCLIAandSerialization(unittest.TestCase):
    """Tests for CLI parsing, agent naming, and JSON output schema."""

    def test_canonical_naming_and_anchor_resolution(self) -> None:
        specs = ["random", "heuristic", "nn:models/a.pt", "nn:backup/a.pt"]
        names = resolve_agent_names(specs)
        self.assertEqual(names, ["random", "heuristic", "nn:a.pt#1", "nn:a.pt#2"])
        self.assertEqual(resolve_anchor_index("heuristic", specs, names), 1)
        self.assertEqual(resolve_anchor_index("nn:backup/a.pt", specs, names), 3)
        self.assertEqual(resolve_anchor_index("nn:a.pt#1", specs, names), 2)

    def test_parse_args_validation(self) -> None:
        args = parse_args(
            [
                "--agents",
                "random",
                "heuristic",
                "nn:models/nn_trans_medium.pt",
                "--games-per-pair",
                "50",
                "--anchor",
                "heuristic",
            ]
        )
        self.assertEqual(args.games_per_pair, 50)
        self.assertEqual(args.bootstrap, 1000)

        with self.assertRaises(SystemExit):
            parse_args(["--agents", "heuristic"])
        with self.assertRaises(SystemExit):
            parse_args(["--agents", "random", "heuristic", "--games-per-pair", "0"])
        with self.assertRaises(SystemExit):
            parse_args(["--agents", "random", "heuristic", "--anchor", "missing"])
        with self.assertRaises(SystemExit):
            parse_args(["--agents", "random", "unknown_bot"])

    def test_results_payload_and_json_schema(self) -> None:
        specs = ["random", "heuristic", "nn:models/m.pt"]
        names = resolve_agent_names(specs)
        wins = np.array([[0.0, 10.0, 5.0], [90.0, 0.0, 35.0], [95.0, 65.0, 0.0]])
        games = np.full((3, 3), 100.0)
        np.fill_diagonal(games, 0.0)
        margins = np.array([[0.0, -3.5, -4.2], [3.5, 0.0, -1.1], [4.2, 1.1, 0.0]])

        results = build_tournament_results(
            specs=specs,
            names=names,
            wins=wins,
            games=games,
            margins=margins,
            anchor_idx=1,
            anchor_elo=1500.0,
            n_bootstrap=200,
            seed=42,
            games_per_pair=100,
            max_concurrent=8,
            battle_format="gen1randombattle",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "elo.json"
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            loaded = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertIn("metadata", loaded)
        self.assertIn("rankings", loaded)
        self.assertIn("pairwise", loaded)
        self.assertEqual(loaded["metadata"]["anchor"], "heuristic")
        self.assertEqual(loaded["rankings"][0]["agent"], "nn:m.pt")
        self.assertEqual(loaded["rankings"][-1]["agent"], "random")
        for key in (
            "agent",
            "spec",
            "elo",
            "ci_low",
            "ci_high",
            "total_wins",
            "total_games",
            "overall_wr",
            "avg_margin",
        ):
            self.assertIn(key, loaded["rankings"][0])

        report = format_elo_report(loaded)
        self.assertIn("Bradley-Terry Elo Rankings", report)
        self.assertIn("Pairwise Win-Rate Matrix", report)


if __name__ == "__main__":
    unittest.main()
