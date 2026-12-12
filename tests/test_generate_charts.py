from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from poke_harness.core.storage import MetricsStore
from scripts import generate_charts

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestGenerateCharts(unittest.TestCase):
    def test_generates_three_valid_png_charts_in_temp_dir(self) -> None:
        pricing_path = Path(__file__).resolve().parent.parent / "benchmarks" / "pricing.json"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "bench.duckdb"
            report_path = root / "llm_suite_report.json"
            out_dir = root / "charts"

            with MetricsStore(db_path) as store:
                store.log_battle(
                    battle_id="ref-b1",
                    agent_name="nn_v5_tiny",
                    opponent_name="heuristic",
                    won=True,
                    total_turns=25,
                    my_remaining_pokemon=3,
                    opponent_remaining_pokemon=0,
                )
                store.log_turn(
                    battle_id="ref-b1",
                    turn_number=1,
                    agent_name="nn_v5_tiny",
                    chosen_action="move:thunderbolt",
                    latency_ms=2.95,
                )

            sample_report = {
                "unified_elo": [
                    {
                        "rank": 1,
                        "agent": "PokeBench-Ref",
                        "kind": "Calibration Agent (107k · 442 KB)",
                        "thinking": "—",
                        "elo": 1790.0,
                        "ci_low": 1760.0,
                        "ci_high": 1820.0,
                        "total_games": 1200,
                        "avg_margin": 1.14,
                        "total_turns": 0,
                        "avg_latency_ms": 2.95,
                        "cache_hit_ratio": None,
                        "cost_per_100_games_usd": 0.0,
                    },
                    {
                        "rank": 2,
                        "agent": "nim-minimax-m3.1-flash",
                        "kind": "LLM (nvidia)",
                        "thinking": "enabled",
                        "elo": 1528.6,
                        "ci_low": 1456.1,
                        "ci_high": 1596.9,
                        "total_games": 100,
                        "avg_margin": -0.81,
                        "total_turns": 2793,
                        "avg_latency_ms": 13558.8,
                        "total_input_tokens": 14854908,
                        "total_output_tokens": 340841,
                        "cache_hit_ratio": 0.5566,
                        "cost_per_100_games_usd": 1.32,
                    },
                    {
                        "rank": 3,
                        "agent": "heuristic",
                        "kind": "Heuristic (Anchor)",
                        "thinking": "—",
                        "elo": 1500.0,
                        "ci_low": 1500.0,
                        "ci_high": 1500.0,
                        "total_games": 1200,
                        "avg_margin": -1.02,
                        "total_turns": 0,
                        "avg_latency_ms": None,
                        "cache_hit_ratio": None,
                        "cost_per_100_games_usd": None,
                    },
                    {
                        "rank": 4,
                        "agent": "zai-glm-4.5-flash",
                        "kind": "LLM (zai)",
                        "thinking": "disabled",
                        "elo": 1465.4,
                        "ci_low": 1384.7,
                        "ci_high": 1538.8,
                        "total_games": 100,
                        "avg_margin": -1.45,
                        "total_turns": 2785,
                        "avg_latency_ms": 9901.7,
                        "total_input_tokens": 13372809,
                        "total_output_tokens": 283509,
                        "cache_hit_ratio": 0.6156,
                        "cost_per_100_games_usd": 1.59,
                    },
                    {
                        "rank": 5,
                        "agent": "nim-laguna-xs-2.1",
                        "kind": "LLM (nvidia)",
                        "thinking": "none",
                        "elo": 1401.1,
                        "ci_low": 1282.9,
                        "ci_high": 1500.0,
                        "total_games": 50,
                        "avg_margin": -0.72,
                        "total_turns": 1412,
                        "avg_latency_ms": 2718.4,
                        "total_input_tokens": 7047972,
                        "total_output_tokens": 144016,
                        "cache_hit_ratio": 0.59,
                        "cost_per_100_games_usd": 0.63,
                    },
                    {
                        "rank": 6,
                        "agent": "random",
                        "kind": "Random Baseline",
                        "thinking": "—",
                        "elo": 728.2,
                        "ci_low": 569.0,
                        "ci_high": 827.1,
                        "total_games": 1200,
                        "avg_margin": -4.54,
                        "total_turns": 0,
                        "avg_latency_ms": None,
                        "cache_hit_ratio": None,
                        "cost_per_100_games_usd": None,
                    },
                ]
            }
            report_path.write_text(json.dumps(sample_report), encoding="utf-8")

            paths = generate_charts.generate_all_charts(
                report_path=report_path,
                db_path=db_path,
                pricing_path=pricing_path,
                out_dir=out_dir,
                dpi=120,
            )

            self.assertEqual(
                [p.name for p in paths],
                [
                    "elo_leaderboard.png",
                    "efficiency_cost_elo.png",
                    "tokens_and_latency.png",
                ],
            )
            for p in paths:
                self.assertTrue(p.is_file(), f"Missing generated chart: {p}")
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(_PNG_SIGNATURE), f"Not a valid PNG: {p}")
                self.assertGreater(len(raw), 10_000, f"Chart unexpectedly tiny: {p}")
