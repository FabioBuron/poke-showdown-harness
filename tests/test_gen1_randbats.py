from __future__ import annotations

import json
import unittest
from pathlib import Path

from poke_env.battle import Move, Pokemon

from poke_harness.core.gen1_randbats import (
    ACTIVE_BELIEF_KEYS,
    BENCH_BELIEF_KEYS,
    compute_belief_features,
    compute_bench_threat_beliefs,
    get_species_move_pool,
    hypergeometric_at_least_one,
    normalize_id,
)


def _make_mon(species: str, *, hp: str = "100/100", level: int = 80) -> Pokemon:
    mon = Pokemon(gen=1, species=species)
    mon.set_hp(hp)
    mon._level = level
    return mon


class TestGen1Randbats(unittest.TestCase):
    def test_priors_json_size_and_species_loadability(self) -> None:
        priors_path = (
            Path(__file__).resolve().parent.parent
            / "src"
            / "poke_harness"
            / "core"
            / "gen1_randbats_priors.json"
        )
        self.assertTrue(priors_path.is_file())
        size_bytes = priors_path.stat().st_size
        self.assertLess(size_bytes, 100 * 1024)

        data = json.loads(priors_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data), 140)
        self.assertEqual(normalize_id("Mr. Mime"), "mrmime")
        self.assertEqual(normalize_id("Farfetch'd"), "farfetchd")
        self.assertEqual(normalize_id("Nidoran-F"), "nidoranf")
        self.assertGreater(len(get_species_move_pool("Mr. Mime")), 0)
        self.assertGreater(len(get_species_move_pool("Farfetch'd")), 0)

    def test_hypergeometric_at_least_one_exact_and_edge_cases(self) -> None:
        self.assertEqual(hypergeometric_at_least_one(10, 0, 4), 0.0)
        self.assertEqual(hypergeometric_at_least_one(10, 2, 0), 0.0)
        self.assertEqual(hypergeometric_at_least_one(0, 2, 4), 0.0)
        self.assertEqual(hypergeometric_at_least_one(4, 1, 4), 1.0)
        self.assertEqual(hypergeometric_at_least_one(5, 2, 4), 1.0)
        # M=6, k=1, r=4 -> P(at least 1) = 1 - (5*4*3*2)/(6*5*4*3) = 4/6 = 2/3
        self.assertAlmostEqual(hypergeometric_at_least_one(6, 1, 4), 2.0 / 3.0, places=9)
        # M=5, k=1, r=2 -> 1 - (4/5)*(3/4) = 2/5 = 0.4
        self.assertAlmostEqual(hypergeometric_at_least_one(5, 1, 2), 0.4, places=9)

    def test_compute_belief_features_updates_with_revealed_moves(self) -> None:
        # Golem pool in Gen 1 Randbats: bodyslam, earthquake, explosion, rockslide (4 moves)
        golem_pool = get_species_move_pool("golem")
        self.assertEqual(
            golem_pool, {"bodyslam", "earthquake", "explosion", "rockslide"}
        )

        # Unrevealed Golem: all 4 moves guaranteed (M=4, r=4)
        b0 = compute_belief_features("golem", set())
        self.assertEqual(set(b0.keys()), set(ACTIVE_BELIEF_KEYS))
        self.assertEqual(b0["prob_explosion"], 1.0)
        self.assertEqual(b0["prob_sleep"], 0.0)
        self.assertAlmostEqual(b0["prob_para"], 0.30, places=6)

        # Reveal explosion -> prob_explosion stays 1.0
        b_exp = compute_belief_features("golem", {"Explosion"})
        self.assertEqual(b_exp["prob_explosion"], 1.0)

        # Tauros pool: blizzard, bodyslam, earthquake, hyperbeam
        b_tauros = compute_belief_features("tauros", set())
        self.assertEqual(b_tauros["prob_freeze_ice"], 1.0)
        self.assertAlmostEqual(b_tauros["prob_para"], 0.30, places=6)

        # Species with >4 moves (e.g. Exeggutor): revealing 4 non-matching moves drops unrevealed probs to 0.0
        exeggutor_pool = get_species_move_pool("exeggutor")
        self.assertGreater(len(exeggutor_pool), 4)
        non_sleep = [m for m in sorted(exeggutor_pool) if m not in {"sleeppowder", "explosion"}]
        if len(non_sleep) >= 4:
            b_4 = compute_belief_features("exeggutor", set(non_sleep[:4]))
            self.assertEqual(b_4["prob_sleep"], 0.0)
            self.assertEqual(b_4["prob_explosion"], 0.0)

        # Primary para move revealed (e.g. Starmie with thunderwave) -> prob_para == 1.0
        b_para = compute_belief_features("starmie", {"Thunder Wave"})
        self.assertEqual(b_para["prob_para"], 1.0)

        # Only bodyslam revealed on a mon with no primary para move in unrevealed pool (e.g. Tauros)
        b_bs_only = compute_belief_features("tauros", {"bodyslam"})
        self.assertAlmostEqual(b_bs_only["prob_para"], 0.30, places=6)

    def test_expected_unrevealed_max_dmg_and_unknown_fallback(self) -> None:
        # Unknown species returns neutral all-zero beliefs
        unknown = compute_belief_features("missingno", {"tackle"})
        self.assertEqual(set(unknown.keys()), set(ACTIVE_BELIEF_KEYS))
        self.assertTrue(all(v == 0.0 for v in unknown.values()))

        unknown_bench = compute_bench_threat_beliefs("missingno", set())
        self.assertEqual(set(unknown_bench.keys()), set(BENCH_BELIEF_KEYS))
        self.assertTrue(all(v == 0.0 for v in unknown_bench.values()))

        # Real Gen 1 physics: Golem (earthquake/rockslide/explosion/bodyslam) vs Gengar (Ghost/Poison)
        # Normal/Explosion deals 0x to Gengar, Earthquake deals 2x to Poison -> expected_unrevealed_max_dmg > 0
        golem = _make_mon("golem", level=80)
        gengar = _make_mon("gengar", level=80)
        beliefs = compute_belief_features("golem", set(), opp_pokemon=golem, my_active=gengar)
        self.assertGreater(beliefs["expected_unrevealed_max_dmg"], 0.5)
        self.assertLessEqual(beliefs["expected_unrevealed_max_dmg"], 1.0)

        # Once all 4 moves are revealed, expected_unrevealed_max_dmg == 0.0
        revealed_4 = compute_belief_features(
            "golem",
            {"bodyslam", "earthquake", "explosion", "rockslide"},
            opp_pokemon=golem,
            my_active=gengar,
        )
        self.assertEqual(revealed_4["expected_unrevealed_max_dmg"], 0.0)

        # Ditto only has Transform (status move) -> 0.0 unrevealed max dmg
        ditto = _make_mon("ditto", level=80)
        b_ditto = compute_belief_features("ditto", set(), opp_pokemon=ditto, my_active=gengar)
        self.assertEqual(b_ditto["expected_unrevealed_max_dmg"], 0.0)

    def test_bench_threat_beliefs_lru_cache_and_mutation_isolation(self) -> None:
        from poke_harness.core.gen1_randbats import _compute_bench_threat_beliefs_cached

        _compute_bench_threat_beliefs_cached.cache_clear()
        d1 = compute_bench_threat_beliefs("Mr. Mime", {"Thunder Wave"})
        info1 = _compute_bench_threat_beliefs_cached.cache_info()
        self.assertEqual(info1.misses, 1)

        # Mutate returned dict; subsequent call must hit cache and return fresh clean dict
        d1["prob_para"] = -999.0
        d1["injected"] = 123.0

        d2 = compute_bench_threat_beliefs("mrmime", {"thunderwave"})
        info2 = _compute_bench_threat_beliefs_cached.cache_info()
        self.assertEqual(info2.hits, 1)
        self.assertEqual(info2.misses, 1)
        self.assertNotIn("injected", d2)
        self.assertEqual(d2["prob_para"], 1.0)
        self.assertIsNot(d1, d2)


if __name__ == "__main__":
    unittest.main()
