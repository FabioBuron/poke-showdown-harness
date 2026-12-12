from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from poke_harness.core.storage import MetricsStore
from scripts import run_llm_suite


def _write_fake_elo_base(path: Path) -> None:
    agents = ["random", "heuristic", "nn:nn_v5_tiny.pt"]
    # 150 games/pair matrix consistent with ~724, 1500, 1779 Elo
    wins = [
        [0.0, 1.0, 0.0],
        [149.0, 0.0, 23.0],
        [150.0, 127.0, 0.0],
    ]
    games = [
        [0, 150, 150],
        [150, 0, 150],
        [150, 150, 0],
    ]
    payload = {
        "rankings": [
            {"agent": "nn:nn_v5_tiny.pt", "elo": 1779.41, "total_games": 300, "avg_margin": 3.1},
            {"agent": "heuristic", "elo": 1500.0, "total_games": 300, "avg_margin": 1.1},
            {"agent": "random", "elo": 723.81, "total_games": 300, "avg_margin": -4.2},
        ],
        "pairwise": {"agents": agents, "wins": wins, "games": games},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _seed_battles(
    store: MetricsStore,
    *,
    agent_name: str,
    opponent_name: str,
    wins: int,
    losses: int,
    prefix: str,
) -> None:
    total = wins + losses
    for idx in range(total):
        won = idx < wins
        bid = f"{prefix}-{agent_name}-{opponent_name}-{idx}"
        store.log_battle(
            battle_id=bid,
            agent_name=agent_name,
            opponent_name=opponent_name,
            won=won,
            total_turns=25,
            my_remaining_pokemon=3 if won else 0,
            opponent_remaining_pokemon=0 if won else 3,
        )
        store.log_turn(
            battle_id=bid,
            turn_number=1,
            agent_name=agent_name,
            chosen_action="move:thunderbolt",
            latency_ms=1200.0,
            retries=0,
            used_fallback=False,
            input_tokens=3000,
            output_tokens=120,
        )


class TestRunLLMSuite(unittest.TestCase):
    def test_resumable_preflight_skip_auto_promotion_and_unified_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "bench.duckdb"
            elo_base_path = root / "elo_base.json"
            suite_path = root / "suite.json"
            report_path = root / "report.json"
            leaderboard_path = root / "leaderboard.md"

            _write_fake_elo_base(elo_base_path)

            suite_cfg = {
                "schema_version": "gen1-bench-2.0",
                "default_games_per_tier": 10,
                "promote_threshold": 0.50,
                "models": [
                    {
                        "id": "model-broken",
                        "provider": "nvidia",
                        "model": "nvidia:broken",
                        "rpm": 32,
                        "max_tokens": 384,
                        "thinking": "disabled",
                        "tier": "auto",
                        "games_per_tier": 10,
                        "enabled": True,
                    },
                    {
                        "id": "model-promoter",
                        "provider": "nvidia",
                        "model": "nvidia:promoter",
                        "rpm": 32,
                        "max_tokens": 384,
                        "thinking": "disabled",
                        "tier": "auto",
                        "games_per_tier": 10,
                        "enabled": True,
                    },
                    {
                        "id": "model-non-promoter",
                        "provider": "zai",
                        "model": "zai:non-promoter",
                        "rpm": 18,
                        "max_tokens": 384,
                        "thinking": "disabled",
                        "tier": "auto",
                        "games_per_tier": 10,
                        "enabled": True,
                    },
                    {
                        "id": "model-disabled-frontier",
                        "provider": "anthropic",
                        "model": "anthropic:claude-sonnet-4-5",
                        "rpm": 20,
                        "max_tokens": 768,
                        "thinking": "disabled",
                        "tier": "both",
                        "games_per_tier": 10,
                        "enabled": False,
                    },
                    {
                        "id": "model-auto-promote",
                        "provider": "nvidia",
                        "model": "nvidia:auto-promote",
                        "rpm": 32,
                        "max_tokens": 384,
                        "thinking": "disabled",
                        "tier": "auto",
                        "games_per_tier": 10,
                        "enabled": False,
                    },
                ],
            }
            suite_path.write_text(json.dumps(suite_cfg), encoding="utf-8")

            # Seed existing DuckDB battles to verify incremental resumption & non-repetition:
            # - model-promoter already has 4/10 v1 wins AND 10/10 v2 already complete -> plays 6 v1, 0 v2!
            # - model-non-promoter already has 2/10 v1 wins -> plays 8 more v1 (ends 4/10 = 40% < 50% -> 0 v2).
            with MetricsStore(db_path) as store:
                _seed_battles(
                    store,
                    agent_name="model-promoter",
                    opponent_name="heuristic",
                    wins=4,
                    losses=0,
                    prefix="pre",
                )
                _seed_battles(
                    store,
                    agent_name="model-promoter",
                    opponent_name="nn:nn_v5_tiny.pt",
                    wins=1,
                    losses=9,
                    prefix="pre",
                )
                _seed_battles(
                    store,
                    agent_name="model-non-promoter",
                    opponent_name="heuristic",
                    wins=2,
                    losses=0,
                    prefix="pre",
                )

            tier_calls: list[tuple[str, str, int]] = []
            preflight_calls: list[str] = []

            def fake_preflight(entry: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
                preflight_calls.append(entry["id"])
                if entry["id"] == "model-broken":
                    return False, {"ok": False, "error": "ModelNotFoundError: 404 simulated"}
                return True, {"ok": True, "action_id": "move:thunderbolt"}

            async def fake_tier_runner(
                *,
                entry: dict[str, Any],
                tier: str,
                missing_games: int,
                target_games: int,
                store: MetricsStore,
                port: str,
                battle_format: str = "gen1randombattle",
                battle_timeout: float = 480.0,
            ) -> dict[str, Any]:
                tier_calls.append((entry["id"], tier, missing_games))
                opp = (
                    run_llm_suite.V1_OPPONENT_NAME
                    if tier == "v1"
                    else run_llm_suite.V2_OPPONENT_NAME
                )
                if missing_games > 0:
                    wins_to_add = missing_games if entry["id"] == "model-promoter" else 2
                    wins_to_add = min(wins_to_add, missing_games)
                    _seed_battles(
                        store,
                        agent_name=entry["id"],
                        opponent_name=opp,
                        wins=wins_to_add,
                        losses=missing_games - wins_to_add,
                        prefix=f"run-{tier}",
                    )
                return {
                    "status": "complete" if missing_games > 0 else "already_complete",
                    "games_played_now": missing_games,
                    "session_input_tokens": missing_games * 10000,
                    "session_output_tokens": missing_games * 300,
                    "session_cached_tokens": missing_games * 6500,
                    "session_llm_turns": missing_games * 4,
                    "session_cache_hit_turns": missing_games * 3,
                    "rate_limit_429_count": 1 if missing_games > 0 else 0,
                    "rate_limit_fatal_count": 0,
                    "error": None,
                }

            report = asyncio.run(
                run_llm_suite.run_suite_async(
                    suite_path=suite_path,
                    tier="auto",
                    games_override=10,
                    promote_threshold=0.50,
                    db_path=db_path,
                    elo_base_path=elo_base_path,
                    report_out=report_path,
                    leaderboard_out=leaderboard_path,
                    n_bootstrap=20,
                    preflight_fn=fake_preflight,
                    tier_runner_fn=fake_tier_runner,
                )
            )

            # Disabled entry must NOT run when --only is omitted.
            self.assertEqual(preflight_calls, ["model-broken", "model-promoter", "model-non-promoter"])
            self.assertNotIn(("model-disabled-frontier", "v1", 10), tier_calls)

            # Resumption: model-promoter played only 6 missing v1 games and 0 v2 (already complete).
            # model-non-promoter played only 8 missing v1 games and ended 4/10 (40% < 50%), so 0 v2.
            self.assertEqual(
                tier_calls,
                [
                    ("model-promoter", "v1", 6),
                    ("model-non-promoter", "v1", 8),
                ],
            )
            self.assertEqual(report["model_outcomes"]["model-promoter"]["v2"]["status"], "already_complete")
            self.assertIn("No promocionado", report["model_outcomes"]["model-non-promoter"]["v2"]["status"])
            self.assertEqual(len(report["skipped_models"]), 1)
            self.assertEqual(report["skipped_models"][0]["id"], "model-broken")

            # Verify unified Elo ordering & anchor.
            elo_by_agent = {r["agent"]: r for r in report["unified_elo"]}
            self.assertAlmostEqual(elo_by_agent["heuristic"]["elo"], 1500.0)
            self.assertGreater(
                elo_by_agent["model-promoter"]["elo"],
                elo_by_agent["model-non-promoter"]["elo"],
            )

            # Verify promotion case on a fresh v1 -> v2 >= 50% model via --only + disabled entry!
            promo_calls: list[tuple[str, str, int]] = []

            async def fake_promo_runner(
                *,
                entry: dict[str, Any],
                tier: str,
                missing_games: int,
                target_games: int,
                store: MetricsStore,
                port: str,
                battle_format: str = "gen1randombattle",
                battle_timeout: float = 480.0,
            ) -> dict[str, Any]:
                promo_calls.append((entry["id"], tier, missing_games))
                opp = (
                    run_llm_suite.V1_OPPONENT_NAME
                    if tier == "v1"
                    else run_llm_suite.V2_OPPONENT_NAME
                )
                wins_to_add = 6 if tier == "v1" else 2
                _seed_battles(
                    store,
                    agent_name=entry["id"],
                    opponent_name=opp,
                    wins=wins_to_add,
                    losses=missing_games - wins_to_add,
                    prefix=f"only-{tier}",
                )
                return {
                    "status": "complete",
                    "games_played_now": missing_games,
                    "session_input_tokens": missing_games * 8000,
                    "session_output_tokens": missing_games * 250,
                    "session_cached_tokens": missing_games * 5000,
                    "session_llm_turns": missing_games * 4,
                    "session_cache_hit_turns": missing_games * 4,
                    "rate_limit_429_count": 0,
                    "rate_limit_fatal_count": 0,
                    "error": None,
                }

            report2 = asyncio.run(
                run_llm_suite.run_suite_async(
                    suite_path=suite_path,
                    tier="auto",
                    only="model-disabled-frontier",
                    games_override=10,
                    promote_threshold=0.50,
                    db_path=db_path,
                    elo_base_path=elo_base_path,
                    report_out=report_path,
                    leaderboard_out=leaderboard_path,
                    n_bootstrap=20,
                    preflight_fn=fake_preflight,
                    tier_runner_fn=fake_promo_runner,
                )
            )
            self.assertEqual(
                promo_calls,
                [
                    ("model-disabled-frontier", "v1", 10),
                    ("model-disabled-frontier", "v2", 10),
                ],
            )
            self.assertEqual(report2["model_outcomes"]["model-disabled-frontier"]["v2"]["status"], "complete")

            md_text = leaderboard_path.read_text(encoding="utf-8")
            self.assertIn("## 1. Leaderboard Oficial PokeBench", md_text)
            self.assertIn("## 2. `PokeBench v1`", md_text)
            self.assertIn("## 3. `PokeBench v2`", md_text)
            self.assertIn("model-promoter", md_text)
            self.assertIn("model-disabled-frontier", md_text)
            self.assertIn("65.0%", md_text)  # cached token ratio preserved from session

            # Verify automatic promotion on a `tier: "auto"` model achieving >= 50% in v1.
            promo_calls.clear()
            report3 = asyncio.run(
                run_llm_suite.run_suite_async(
                    suite_path=suite_path,
                    tier="auto",
                    only="model-auto-promote",
                    games_override=10,
                    promote_threshold=0.50,
                    db_path=db_path,
                    elo_base_path=elo_base_path,
                    report_out=report_path,
                    leaderboard_out=leaderboard_path,
                    n_bootstrap=20,
                    preflight_fn=fake_preflight,
                    tier_runner_fn=fake_promo_runner,
                )
            )
            self.assertEqual(
                promo_calls,
                [
                    ("model-auto-promote", "v1", 10),
                    ("model-auto-promote", "v2", 10),
                ],
            )
            self.assertEqual(
                report3["model_outcomes"]["model-auto-promote"]["v2"]["status"],
                "Promocionado (v1 >= 50%)",
            )

    def test_h1_excluded_no_duplicates_and_only_official_calibration_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = root / "bench.duckdb"
            elo_base_path = root / "elo_base.json"
            suite_path = root / "suite.json"
            report_path = root / "report.json"
            leaderboard_path = root / "leaderboard.md"
            pricing_path = root / "pricing.json"

            # Include an intermediate historical RL agent (`nn:nn_v5_medium.pt`) that must NOT appear.
            agents = ["random", "heuristic", "nn:nn_v5_medium.pt", "nn:nn_v5_tiny.pt"]
            wins = [
                [0.0, 1.0, 0.0, 0.0],
                [149.0, 0.0, 45.0, 23.0],
                [150.0, 105.0, 0.0, 68.0],
                [150.0, 127.0, 82.0, 0.0],
            ]
            games = [
                [0, 150, 150, 150],
                [150, 0, 150, 150],
                [150, 150, 0, 150],
                [150, 150, 150, 0],
            ]
            elo_base_path.write_text(
                json.dumps(
                    {
                        "rankings": [
                            {"agent": "nn:nn_v5_tiny.pt", "elo": 1779.4, "total_games": 450, "avg_margin": 1.14},
                            {"agent": "nn:nn_v5_medium.pt", "elo": 1700.0, "total_games": 450, "avg_margin": 0.6},
                            {"agent": "heuristic", "elo": 1500.0, "total_games": 450, "avg_margin": -1.02},
                            {"agent": "random", "elo": 728.0, "total_games": 450, "avg_margin": -4.54},
                        ],
                        "pairwise": {"agents": agents, "wins": wins, "games": games},
                    }
                ),
                encoding="utf-8",
            )
            pricing_path.write_text(
                json.dumps(
                    {
                        "models": {
                            "PokeBench-Ref": {"input_per_1m_usd": 0.0, "cached_input_per_1m_usd": 0.0, "output_per_1m_usd": 0.0},
                            "zai-glm-4.5-flash": {"input_per_1m_usd": 0.20, "cached_input_per_1m_usd": 0.03, "output_per_1m_usd": 1.10},
                        }
                    }
                ),
                encoding="utf-8",
            )
            suite_path.write_text(
                json.dumps(
                    {
                        "schema_version": "gen1-bench-2.0",
                        "promote_threshold": 0.50,
                        "models": [
                            {
                                "id": "zai-glm-4.5-flash",
                                "provider": "zai",
                                "model": "zai:glm-4.5-flash",
                                "v2_db_agent_id": "zai-glm-4.5-flash-h2",
                                "rpm": 18,
                                "thinking": "disabled",
                                "tier": "auto",
                                "games_per_tier": 50,
                                "enabled": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with MetricsStore(db_path) as store:
                # Seed v1 clean, legacy h1.0 v2 (must be ignored), clean -h2 v2, and orphan -h2.
                _seed_battles(store, agent_name="zai-glm-4.5-flash", opponent_name="heuristic", wins=25, losses=25, prefix="v1")
                _seed_battles(store, agent_name="zai-glm-4.5-flash", opponent_name="nn:nn_v5_tiny.pt", wins=1, losses=49, prefix="h1")
                _seed_battles(store, agent_name="zai-glm-4.5-flash-h2", opponent_name="nn:nn_v5_tiny.pt", wins=4, losses=46, prefix="h2")
                _seed_battles(store, agent_name="extra-model-h2", opponent_name="nn:nn_v5_tiny.pt", wins=2, losses=8, prefix="orphan")

            report_path.write_text(
                json.dumps(
                    {
                        "runtime_telemetry": {
                            "zai-glm-4.5-flash": {
                                "v1": {"input_tokens": 150000, "cached_tokens": 90000, "output_tokens": 6000, "rate_limit_429_count": 3, "rate_limit_fatal_count": 0, "cache_hit_ratio": 0.60},
                            },
                            "zai-glm-4.5-flash-h2": {
                                "v2": {"input_tokens": 150000, "cached_tokens": 90000, "output_tokens": 6000, "rate_limit_429_count": 1, "rate_limit_fatal_count": 0, "cache_hit_ratio": 0.60},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            report = asyncio.run(
                run_llm_suite.run_suite_async(
                    suite_path=suite_path,
                    pricing_path=pricing_path,
                    db_path=db_path,
                    elo_base_path=elo_base_path,
                    report_out=report_path,
                    leaderboard_out=leaderboard_path,
                    leaderboard_only=True,
                    n_bootstrap=20,
                )
            )

            agent_names = [row["agent"] for row in report["unified_elo"]]
            self.assertEqual(set(agent_names), {"PokeBench-Ref", "zai-glm-4.5-flash", "heuristic", "random"})
            self.assertNotIn("nn:nn_v5_medium.pt", agent_names)
            self.assertNotIn("zai-glm-4.5-flash-h2", agent_names)
            self.assertNotIn("extra-model-h2", agent_names)

            elo_by_agent = {row["agent"]: row for row in report["unified_elo"]}
            self.assertEqual(elo_by_agent["PokeBench-Ref"]["cost_per_100_games_usd"], 0.0)
            zai_row = elo_by_agent["zai-glm-4.5-flash"]
            self.assertEqual(zai_row["v1_stats"]["wins"], 25)
            self.assertEqual(zai_row["v2_stats"]["wins"], 4)  # clean -h2 v2, NOT h1.0 (1 win)
            self.assertEqual(len(report["gen1_bench_v2"]), 1)
            self.assertEqual(report["gen1_bench_v2"][0]["id"], "zai-glm-4.5-flash")
            self.assertEqual(report["gen1_bench_v2"][0]["wins"], 4)

            md_text = leaderboard_path.read_text(encoding="utf-8")
            self.assertNotIn("-h2", md_text)
            self.assertNotIn("nn_v5_medium", md_text)

    def test_api_cost_calculation_from_pricing_json(self) -> None:
        pricing_path = Path(__file__).resolve().parent.parent / "benchmarks" / "pricing.json"
        pricing_models = run_llm_suite.load_pricing_config(pricing_path)
        self.assertIn("PokeBench-Ref", pricing_models)
        for model_id in (
            "nim-minimax-m3.1-flash",
            "zai-glm-4.5-flash",
            "nim-nemotron-3-ultra-550b",
            "nim-laguna-xs-2.1",
            "nim-nemotron-3.5-super-120b",
            "nim-nemotron-3.5-lightning-30b",
        ):
            self.assertIn(model_id, pricing_models)

        ref_cost = run_llm_suite.compute_api_cost_per_100_games(
            total_battles=100,
            total_input_tokens=0,
            total_output_tokens=0,
            cache_hit_ratio=None,
            pricing_entry=pricing_models["PokeBench-Ref"],
        )
        self.assertEqual(ref_cost["cost_per_100_games_usd"], 0.0)

        # 50 games, 10M total input tokens at 60% cached (4M uncached, 6M cached), 500k output tokens
        # MiniMax M3.1 rates: in=0.15, cached=0.015, out=0.60
        # Total = 4*0.15 + 6*0.015 + 0.5*0.60 = 0.60 + 0.09 + 0.30 = $0.99 -> $1.98 per 100 games
        mm_cost = run_llm_suite.compute_api_cost_per_100_games(
            total_battles=50,
            total_input_tokens=10_000_000,
            total_output_tokens=500_000,
            cache_hit_ratio=0.60,
            pricing_entry=pricing_models["nim-minimax-m3.1-flash"],
        )
        self.assertAlmostEqual(mm_cost["total_cost_usd"], 0.99, places=6)
        self.assertAlmostEqual(mm_cost["cost_per_100_games_usd"], 1.98, places=4)

        missing_cost = run_llm_suite.compute_api_cost_per_100_games(
            total_battles=50,
            total_input_tokens=100_000,
            total_output_tokens=10_000,
            cache_hit_ratio=0.5,
            pricing_entry=None,
        )
        self.assertIsNone(missing_cost["cost_per_100_games_usd"])
