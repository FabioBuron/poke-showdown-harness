from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace

from poke_env.battle import Battle, Move, Pokemon, PokemonType, Status

from poke_harness.core.state import (
    _extract_active_pokemon,
    compute_bench_multipliers,
    extract_battle_state,
)


def _make_gen1_pokemon(
    species: str,
    *,
    move_ids: list[str] | None = None,
    hp: str = "100/100",
    active: bool = False,
    status: Status | None = None,
) -> Pokemon:
    pokemon = Pokemon(gen=1, species=species)
    for move_id in move_ids or []:
        pokemon._moves[move_id] = Move(move_id, gen=1)
    pokemon.set_hp(hp)
    pokemon._active = active
    pokemon._status = status
    return pokemon


class TestComputeBenchMultipliers(unittest.TestCase):
    def test_mixed_moves_and_dual_type_opponent(self) -> None:
        # Jolteon (Electric) with Thunderbolt (95 bp), Pin Missile (14 bp), Thunder Wave (0 bp)
        # vs Gyarados (Water/Flying): Thunderbolt deals 4x, Pin Missile deals 0.5x.
        jolteon = _make_gen1_pokemon(
            "jolteon",
            move_ids=["thunderbolt", "pinmissile", "thunderwave"],
        )
        gyarados = _make_gen1_pokemon("gyarados")

        offensive, defensive = compute_bench_multipliers(jolteon, gyarados)

        self.assertEqual(offensive, 4.0)
        self.assertEqual(defensive, 1.0)

    def test_four_times_defensive_weakness(self) -> None:
        # Golem (Rock/Ground) takes 4x from Water and 4x from Grass.
        golem = _make_gen1_pokemon("golem", move_ids=["earthquake"])
        starmie = _make_gen1_pokemon("starmie")  # Water / Psychic

        offensive, defensive = compute_bench_multipliers(golem, starmie)

        self.assertEqual(offensive, 1.0)
        self.assertEqual(defensive, 4.0)

    def test_immunity_offensive_multiplier_is_zero(self) -> None:
        # In Gen 1, Ghost-type Lick (20 bp) deals 0x to Psychic-type Alakazam.
        haunter = _make_gen1_pokemon("haunter", move_ids=["lick", "hypnosis"])
        alakazam = _make_gen1_pokemon("alakazam")

        offensive, defensive = compute_bench_multipliers(haunter, alakazam)

        self.assertEqual(offensive, 0.0)
        self.assertEqual(defensive, 2.0)

    def test_normal_immunity_vs_ghost(self) -> None:
        snorlax = _make_gen1_pokemon("snorlax", move_ids=["bodyslam", "rest"])
        gengar = _make_gen1_pokemon("gengar")

        offensive, defensive = compute_bench_multipliers(snorlax, gengar)

        self.assertEqual(offensive, 0.0)
        self.assertEqual(defensive, 1.0)

    def test_status_only_and_no_moves_return_zero_offensive(self) -> None:
        chansey_status = _make_gen1_pokemon(
            "chansey",
            move_ids=["thunderwave", "softboiled"],
        )
        chansey_empty = _make_gen1_pokemon("chansey", move_ids=[])
        zapdos = _make_gen1_pokemon("zapdos")

        off_status, def_status = compute_bench_multipliers(chansey_status, zapdos)
        off_empty, def_empty = compute_bench_multipliers(chansey_empty, zapdos)

        self.assertEqual(off_status, 0.0)
        self.assertEqual(def_status, 1.0)
        self.assertEqual(off_empty, 0.0)
        self.assertEqual(def_empty, 1.0)

    def test_opponent_with_none_and_no_valid_types(self) -> None:
        golem = _make_gen1_pokemon("golem", move_ids=["rockslide"])
        mono_with_none = SimpleNamespace(
            types=[PokemonType.ELECTRIC, None],
            damage_multiplier=lambda move: 1.0,
        )
        off_mono, def_mono = compute_bench_multipliers(golem, mono_with_none)  # type: ignore[arg-type]
        self.assertEqual(off_mono, 1.0)
        self.assertEqual(def_mono, 0.0)

        typeless_none = SimpleNamespace(
            types=[None],
            damage_multiplier=lambda move: 1.0,
        )
        off_none, def_none = compute_bench_multipliers(golem, typeless_none)  # type: ignore[arg-type]
        self.assertEqual(off_none, 1.0)
        self.assertEqual(def_none, 1.0)

        typeless_empty = SimpleNamespace(
            types=[],
            damage_multiplier=lambda move: 1.0,
        )
        _, def_empty = compute_bench_multipliers(golem, typeless_empty)  # type: ignore[arg-type]
        self.assertEqual(def_empty, 1.0)


class TestExtractBattleState(unittest.TestCase):
    def test_extract_battle_state_end_to_end(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-42",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        battle._turn = 7
        battle._force_switch = [False]

        my_active = _make_gen1_pokemon(
            "alakazam",
            move_ids=["psychic", "bodyslam", "reflect"],
            hp="80/100",
            active=True,
        )
        bench_jolteon = _make_gen1_pokemon(
            "jolteon",
            move_ids=["thunderbolt", "thunderwave"],
            hp="100/100",
        )
        bench_chansey_status = _make_gen1_pokemon(
            "chansey",
            move_ids=["thunderwave", "softboiled"],
            hp="65/100",
            status=Status.PAR,
        )
        bench_fainted = _make_gen1_pokemon(
            "snorlax",
            move_ids=["bodyslam"],
            hp="0/100",
            status=Status.FNT,
        )

        battle._team = {
            "p1: Alakazam": my_active,
            "p1: Jolteon": bench_jolteon,
            "p1: Chansey": bench_chansey_status,
            "p1: Snorlax": bench_fainted,
        }
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = [bench_jolteon, bench_chansey_status]

        opp_active = _make_gen1_pokemon(
            "gyarados",
            hp="50/100",
            active=True,
        )
        opp_fainted = _make_gen1_pokemon(
            "gengar",
            hp="0/100",
            status=Status.FNT,
        )
        battle._opponent_team = {
            "p2: Gyarados": opp_active,
            "p2: Gengar": opp_fainted,
        }

        state = extract_battle_state(battle)

        self.assertEqual(state.turn, 7)
        self.assertFalse(state.force_switch)
        self.assertEqual(state.my_active.species, "alakazam")
        self.assertAlmostEqual(state.my_active.hp_fraction, 0.8)
        self.assertEqual(state.my_active.types, ["psychic"])
        self.assertEqual(state.my_active.base_speed, 120)

        self.assertEqual(len(state.my_moves), 3)
        self.assertEqual(state.my_moves[0].id, "psychic")
        self.assertEqual(state.my_moves[0].type_multiplier, 1.0)
        self.assertTrue(state.my_moves[0].is_stab)
        self.assertEqual(state.my_moves[1].id, "bodyslam")
        self.assertFalse(state.my_moves[1].is_stab)
        self.assertEqual(state.my_moves[2].id, "reflect")
        self.assertEqual(state.my_moves[2].base_power, 0)
        self.assertFalse(state.my_moves[2].is_stab)

        self.assertEqual(state.opponent_active.species, "gyarados")
        self.assertAlmostEqual(state.opponent_active.hp_fraction, 0.5)
        self.assertEqual(state.opponent_active.types, ["water", "flying"])
        self.assertEqual(state.opponent_active.base_speed, 81)
        self.assertEqual(state.opponent_remaining_pokemon, 5)

        self.assertEqual(len(state.my_bench), 3)
        by_species = {p.species: p for p in state.my_bench}

        self.assertEqual(by_species["jolteon"].offensive_multiplier, 4.0)
        self.assertEqual(by_species["jolteon"].defensive_multiplier, 1.0)
        self.assertFalse(by_species["jolteon"].fainted)
        self.assertTrue(by_species["jolteon"].can_switch)

        self.assertEqual(by_species["chansey"].offensive_multiplier, 0.0)
        self.assertEqual(by_species["chansey"].defensive_multiplier, 1.0)
        self.assertEqual(by_species["chansey"].status, "par")
        self.assertFalse(by_species["chansey"].fainted)
        self.assertTrue(by_species["chansey"].can_switch)

        self.assertEqual(by_species["snorlax"].offensive_multiplier, 1.0)
        self.assertEqual(by_species["snorlax"].defensive_multiplier, 1.0)
        self.assertTrue(by_species["snorlax"].fainted)
        self.assertFalse(by_species["snorlax"].can_switch)

    def test_base_speed_fallback_when_spe_missing(self) -> None:
        pokemon = _make_gen1_pokemon("alakazam", active=True)
        pokemon._base_stats = {"hp": 55, "atk": 50}

        extracted = _extract_active_pokemon(pokemon)
        self.assertEqual(extracted.base_speed, 0)

        pokemon._base_stats = None  # type: ignore[assignment]
        extracted_none = _extract_active_pokemon(pokemon)
        self.assertEqual(extracted_none.base_speed, 0)

    def test_can_switch_false_when_trapped(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-99",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        my_active = _make_gen1_pokemon(
            "jolteon",
            move_ids=["thunderbolt", "thunderwave"],
            active=True,
        )
        healthy_bench = _make_gen1_pokemon(
            "snorlax",
            move_ids=["bodyslam"],
            hp="100/100",
        )
        opp_active = _make_gen1_pokemon("gyarados", active=True)

        battle._team = {
            "p1: Jolteon": my_active,
            "p1: Snorlax": healthy_bench,
        }
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = []
        battle._opponent_team = {"p2: Gyarados": opp_active}

        state = extract_battle_state(battle)

        self.assertTrue(state.my_moves[0].is_stab)
        self.assertFalse(state.my_moves[1].is_stab)
        self.assertEqual(len(state.my_bench), 1)
        self.assertFalse(state.my_bench[0].fainted)
        self.assertFalse(state.my_bench[0].can_switch)


if __name__ == "__main__":
    unittest.main()
