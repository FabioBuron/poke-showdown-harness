from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace

from poke_env.battle import Battle, Effect, Move, Pokemon, PokemonType, SideCondition, Status

from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.state import (
    BattleHistoryTracker,
    _extract_active_pokemon,
    cleanup_battle_history,
    compute_bench_multipliers,
    est_max_hp,
    est_stat,
    extract_battle_state,
)


def _make_gen1_pokemon(
    species: str,
    *,
    move_ids: list[str] | None = None,
    hp: str = "100/100",
    active: bool = False,
    status: Status | None = None,
    level: int = 80,
) -> Pokemon:
    pokemon = Pokemon(gen=1, species=species)
    for move_id in move_ids or []:
        pokemon._moves[move_id] = Move(move_id, gen=1)
    pokemon.set_hp(hp)
    pokemon._active = active
    pokemon._status = status
    pokemon._level = level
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

    def test_gen1_tactical_move_flags_and_expected_damage(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-tactical",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        # Snorlax vs Chansey: physical Body Slam should deal much higher expected_damage than Ice Beam.
        my_active = _make_gen1_pokemon(
            "snorlax",
            move_ids=[
                "bodyslam",
                "icebeam",
                "rest",
                "amnesia",
            ],
            hp="100/100",
            active=True,
        )
        opp_active = _make_gen1_pokemon("chansey", hp="100/100", active=True)
        battle._team = {"p1: Snorlax": my_active}
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = []
        battle._opponent_team = {"p2: Chansey": opp_active}

        state = extract_battle_state(battle)
        by_id = {m.id: m for m in state.my_moves}

        self.assertGreater(by_id["bodyslam"].expected_damage, by_id["icebeam"].expected_damage)
        self.assertFalse(by_id["bodyslam"].inflicts_paralyze)
        self.assertFalse(by_id["bodyslam"].inflicts_sleep)

        self.assertTrue(by_id["rest"].is_heal)
        self.assertFalse(by_id["rest"].inflicts_sleep)
        self.assertEqual(by_id["rest"].expected_damage, 0.0)

        self.assertTrue(by_id["amnesia"].is_self_boost)
        self.assertEqual(by_id["amnesia"].expected_damage, 0.0)

        # Check active base stats & matchup multipliers
        self.assertEqual(state.my_active.base_hp, 160)
        self.assertEqual(state.my_active.base_atk, 110)
        self.assertEqual(state.opponent_active.base_hp, 250)
        self.assertEqual(state.opponent_active.base_def, 5)
        self.assertEqual(state.my_active.offensive_multiplier, 1.0)
        self.assertEqual(state.my_active.defensive_multiplier, 1.0)

    def test_status_boost_priority_flags_sleep_clause_and_outspeeds(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-status",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        my_active = _make_gen1_pokemon(
            "venusaur",
            move_ids=["sleeppowder", "thunderwave", "toxic", "swordsdance", "quickattack"],
            active=True,
        )
        # Venusaur base_speed 80, Alakazam base_speed 120 -> normally Alakazam outspeeds.
        # With Alakazam paralyzed (0.25x -> 30), Venusaur outspeeds!
        opp_active = _make_gen1_pokemon(
            "alakazam",
            active=True,
            status=Status.PAR,
        )
        opp_fainted = _make_gen1_pokemon(
            "gengar",
            hp="0/100",
            status=Status.FNT,
        )
        battle._team = {"p1: Venusaur": my_active}
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = []
        battle._opponent_team = {
            "p2: Alakazam": opp_active,
            "p2: Gengar": opp_fainted,
        }

        state = extract_battle_state(battle)
        by_id = {m.id: m for m in state.my_moves}

        self.assertTrue(by_id["sleeppowder"].inflicts_sleep)
        self.assertTrue(by_id["thunderwave"].inflicts_paralyze)
        self.assertTrue(by_id["toxic"].inflicts_other_status)
        self.assertTrue(by_id["swordsdance"].is_self_boost)
        self.assertTrue(by_id["quickattack"].has_priority)

        # Fainted sleeping opponent does NOT trigger Sleep Clause
        self.assertFalse(state.opponent_has_sleep)
        # Paralyzed Alakazam (30 eff speed) is slower than Venusaur (80 eff speed)
        self.assertEqual(state.outspeeds, 1.0)

        # Alive sleeping opponent DOES trigger Sleep Clause, and +6 speed boost flips outspeeds
        opp_alive_sleep = _make_gen1_pokemon("snorlax", hp="50/100", status=Status.SLP)
        opp_active._status = None
        opp_active._boosts["spe"] = 2  # 120 * 2 = 240 > 80
        battle._opponent_team["p2: Snorlax"] = opp_alive_sleep
        state2 = extract_battle_state(battle)
        self.assertTrue(state2.opponent_has_sleep)
        self.assertEqual(state2.outspeeds, 0.0)

    def test_recharge_move_missing_priority_does_not_raise(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-recharge",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        my_active = _make_gen1_pokemon("snorlax", active=True)
        recharge_move = Move("recharge", gen=1)
        opp_active = _make_gen1_pokemon("chansey", active=True)

        battle._team = {"p1: Snorlax": my_active}
        battle._available_moves = [recharge_move]
        battle._available_switches = []
        battle._opponent_team = {"p2: Chansey": opp_active}

        state = extract_battle_state(battle)
        self.assertEqual(len(state.my_moves), 1)
        self.assertFalse(state.my_moves[0].has_priority)
        self.assertEqual(state.my_moves[0].expected_damage, 0.0)

    def test_gen1_level_scaling_and_stat_helpers(self) -> None:
        self.assertEqual(est_max_hp(100, 100), float(int(((100 + 15) * 2 + 63) * 100 / 100) + 100 + 10))
        self.assertEqual(est_stat(100, 100), float(int(((100 + 15) * 2 + 63) * 100 / 100) + 5))

        battle = Battle(
            "battle-gen1randombattle-level",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        # Level 100 Venusaur (base_speed=80) vs Level 60 Alakazam (base_speed=120)
        # est_stat(80, 100) = 258 > est_stat(120, 60) = 204 -> Venusaur outspeeds!
        my_active = _make_gen1_pokemon("venusaur", move_ids=["bodyslam"], active=True, level=100)
        opp_active = _make_gen1_pokemon("alakazam", active=True, level=60)
        battle._team = {"p1: Venusaur": my_active}
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = []
        battle._opponent_team = {"p2: Alakazam": opp_active}

        state_high = extract_battle_state(battle)
        self.assertEqual(state_high.my_active.level, 100)
        self.assertEqual(state_high.opponent_active.level, 60)
        self.assertEqual(state_high.outspeeds, 1.0)
        dmg_high = state_high.my_moves[0].expected_damage

        # Drop Venusaur to level 50 -> slower and lower expected damage
        my_active._level = 50
        state_low = extract_battle_state(battle)
        self.assertEqual(state_low.outspeeds, 0.0)
        self.assertLess(state_low.my_moves[0].expected_damage, dmg_high)

    def test_fixed_damage_explosion_high_crit_kills_and_accuracy_weighted(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-specialmoves",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        my_active = _make_gen1_pokemon(
            "gengar",
            move_ids=["seismictoss", "sonicboom", "dragonrage", "superfang"],
            active=True,
            level=80,
        )
        opp_active = _make_gen1_pokemon("snorlax", hp="60/100", active=True, level=80)
        opp_max_hp = est_max_hp(opp_active.base_stats["hp"], 80)

        battle._team = {"p1: Gengar": my_active}
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = []
        battle._opponent_team = {"p2: Snorlax": opp_active}

        state = extract_battle_state(battle)
        by_id = {m.id: m for m in state.my_moves}
        self.assertAlmostEqual(by_id["seismictoss"].expected_damage, 80.0 / opp_max_hp, places=5)
        self.assertAlmostEqual(by_id["sonicboom"].expected_damage, 20.0 / opp_max_hp, places=5)
        self.assertAlmostEqual(by_id["dragonrage"].expected_damage, 40.0 / opp_max_hp, places=5)
        self.assertAlmostEqual(by_id["superfang"].expected_damage, 0.3, places=5)

        # Immunity overrides fixed damage
        opp_ghost = _make_gen1_pokemon("gengar", active=True, level=80)
        battle._opponent_team = {"p2: Gengar": opp_ghost}
        state_ghost = extract_battle_state(battle)
        by_id_ghost = {m.id: m for m in state_ghost.my_moves}
        self.assertEqual(by_id_ghost["seismictoss"].expected_damage, 0.0)
        self.assertEqual(by_id_ghost["sonicboom"].expected_damage, 0.0)

        # Explosion half-def + is_self_ko, Slash high-crit ignores def boosts, kills_opponent & acc_weighted
        golem = _make_gen1_pokemon(
            "golem",
            move_ids=["explosion", "slash", "fireblast"],
            active=True,
            level=80,
        )
        cloyster = _make_gen1_pokemon("cloyster", hp="20/100", active=True, level=80)
        cloyster._boosts["def"] = 4
        battle._team = {"p1: Golem": golem}
        battle._available_moves = list(golem.moves.values())
        battle._opponent_team = {"p2: Cloyster": cloyster}

        state_exp = extract_battle_state(battle)
        by_id_exp = {m.id: m for m in state_exp.my_moves}
        self.assertTrue(by_id_exp["explosion"].is_self_ko)
        self.assertFalse(by_id_exp["slash"].is_self_ko)
        self.assertTrue(by_id_exp["explosion"].kills_opponent)
        # accuracy_weighted_damage <= min(expected_damage, opp_hp) * acc
        fb = by_id_exp["fireblast"]
        self.assertLessEqual(fb.accuracy_weighted_damage, 0.2 + 1e-6)
        self.assertGreater(by_id_exp["slash"].expected_damage, 0.0)

    def test_bench_slot_alignment_after_fainted_pokemon_and_bench_flags(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-benchalign",
            "player1",
            logging.getLogger("test_state"),
            gen=1,
        )
        my_active = _make_gen1_pokemon("snorlax", move_ids=["bodyslam"], active=True, level=80)
        fainted_first = _make_gen1_pokemon("chansey", hp="0/100", status=Status.FNT, level=80)
        alive_fast = _make_gen1_pokemon("jolteon", hp="90/100", status=None, level=80)
        alive_sleep = _make_gen1_pokemon("exeggutor", hp="80/100", status=Status.SLP, level=80)
        alive_par = _make_gen1_pokemon("starmie", hp="70/100", status=Status.PAR, level=80)
        opp_active = _make_gen1_pokemon("alakazam", active=True, level=80)

        # Put fainted pokemon FIRST in battle.team before alive switches
        battle._team = {
            "p1: Snorlax": my_active,
            "p1: Chansey": fainted_first,
            "p1: Jolteon": alive_fast,
            "p1: Exeggutor": alive_sleep,
            "p1: Starmie": alive_par,
        }
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = [alive_fast, alive_sleep, alive_par]
        battle._opponent_team = {"p2: Alakazam": opp_active}

        state = extract_battle_state(battle)
        mask = get_action_mask(battle)

        # my_bench[0..2] must align 1-to-1 with available_switches and mask[4..6]
        self.assertEqual([b.species for b in state.my_bench], ["jolteon", "exeggutor", "starmie", "chansey"])
        for idx, bench_mon in enumerate(state.my_bench):
            self.assertEqual(bench_mon.can_switch, mask[4 + idx])
            if bench_mon.can_switch:
                order = action_index_to_order(battle, 4 + idx)
                self.assertEqual(order.order.species, bench_mon.species)

        self.assertEqual(state.my_bench[0].bench_outspeeds, 1.0)  # Jolteon 130 > Alakazam 120
        self.assertFalse(state.my_bench[0].is_incapacitated)
        self.assertFalse(state.my_bench[0].is_paralyzed)

        self.assertTrue(state.my_bench[1].is_incapacitated)
        self.assertFalse(state.my_bench[1].is_paralyzed)

        self.assertEqual(state.my_bench[2].bench_outspeeds, 0.0)  # Paralyzed Starmie 115*0.25 < 120
        self.assertTrue(state.my_bench[2].is_paralyzed)
        self.assertFalse(state.my_bench[2].is_incapacitated)

    def test_v3_perception_volatiles_screens_burn_threat_pp_and_opp_bench(self) -> None:
        # 1. Volatiles, screens, burn, high-crit ignoring screens, PP fraction
        tauros = _make_gen1_pokemon(
            "tauros",
            move_ids=["bodyslam", "slash"],
            hp="100/100",
            active=True,
            status=Status.BRN,
        )
        tauros._effects = {Effect.SUBSTITUTE: 1, Effect.CONFUSION: 1}
        bodyslam = tauros.moves["bodyslam"]
        bodyslam._current_pp = bodyslam.max_pp // 2

        chansey = _make_gen1_pokemon(
            "chansey",
            move_ids=["icebeam", "softboiled", "thunderwave"],
            hp="100/100",
            active=True,
        )
        chansey._effects = {Effect.LEECH_SEED: 1, Effect.WRAP: 1}

        snorlax_opp = _make_gen1_pokemon(
            "snorlax",
            move_ids=["bodyslam"],
            hp="70/100",
            status=Status.FRZ,
        )
        fainted_opp = _make_gen1_pokemon(
            "golem",
            hp="0/100",
            status=Status.FNT,
        )

        bench_brn = _make_gen1_pokemon("lapras", hp="80/100", status=Status.BRN)

        battle = SimpleNamespace(
            battle_tag="battle-gen1randombattle-v3",
            turn=12,
            active_pokemon=tauros,
            opponent_active_pokemon=chansey,
            available_moves=[bodyslam, tauros.moves["slash"]],
            available_switches=[bench_brn],
            team={"p1: Tauros": tauros, "p1: Lapras": bench_brn},
            opponent_team={
                "p2: Chansey": chansey,
                "p2: Golem": fainted_opp,
                "p2: Snorlax": snorlax_opp,
            },
            side_conditions={SideCondition.LIGHT_SCREEN: 1},
            opponent_side_conditions={SideCondition.REFLECT: 1},
            force_switch=False,
            max_team_size=6,
        )

        state = extract_battle_state(battle)

        # Global flags
        self.assertTrue(state.opponent_has_freeze)
        self.assertEqual(state.opp_unrevealed_count, 3)

        # Volatiles & screens
        self.assertTrue(state.my_active.has_substitute)
        self.assertTrue(state.my_active.is_confused)
        self.assertTrue(state.my_active.has_light_screen)
        self.assertFalse(state.my_active.has_reflect)
        self.assertTrue(state.opponent_active.has_leech_seed)
        self.assertTrue(state.opponent_active.is_trapped)
        self.assertTrue(state.opponent_active.has_reflect)

        # Move PP fraction
        self.assertAlmostEqual(state.my_moves[0].pp_fraction, 0.5, places=6)
        self.assertEqual(state.my_bench[0].is_burned_or_poisoned, True)

        # Burn + Reflect halves physical damage vs unburned/no-Reflect; Slash ignores Reflect
        tauros_clean = _make_gen1_pokemon(
            "tauros", move_ids=["bodyslam", "slash"], hp="100/100", active=True
        )
        battle_clean = SimpleNamespace(
            battle_tag="battle-gen1randombattle-v3-clean",
            turn=12,
            active_pokemon=tauros_clean,
            opponent_active_pokemon=chansey,
            available_moves=[tauros_clean.moves["bodyslam"], tauros_clean.moves["slash"]],
            available_switches=[],
            team={"p1: Tauros": tauros_clean},
            opponent_team={"p2: Chansey": chansey},
            side_conditions={},
            opponent_side_conditions={},
            force_switch=False,
            max_team_size=6,
        )
        clean_state = extract_battle_state(battle_clean)
        # Burn + Reflect reduces Body Slam expected damage significantly, while Tauros
        # (base Spe 110 -> 255/256 crit rate on Slash) ignores Burn + Reflect on crits.
        self.assertLess(
            state.my_moves[0].expected_damage,
            clean_state.my_moves[0].expected_damage * 0.6,
        )
        self.assertAlmostEqual(
            state.my_moves[1].expected_damage,
            clean_state.my_moves[1].expected_damage,
            delta=0.01,
        )

        # Opponent threat: Chansey has icebeam, softboiled, thunderwave (< 4 moves -> also conservative STAB)
        self.assertGreater(state.opp_max_expected_damage, 0.0)
        self.assertFalse(state.opp_can_ko_me)
        self.assertTrue(state.opp_has_revealed_recovery)
        self.assertTrue(state.opp_has_revealed_status)

        # Opponent bench ordering: alive Snorlax before fainted Golem
        self.assertEqual(
            [m.species for m in state.opponent_bench],
            ["snorlax", "golem"],
        )
        self.assertFalse(state.opponent_bench[0].is_fainted)
        self.assertTrue(state.opponent_bench[0].is_incapacitated)
        self.assertTrue(state.opponent_bench[1].is_fainted)

    def test_opp_can_ko_me_with_unrevealed_stab_when_low_hp(self) -> None:
        tauros = _make_gen1_pokemon("tauros", move_ids=["bodyslam"], hp="10/100", active=True)
        alakazam = _make_gen1_pokemon("alakazam", move_ids=[], hp="100/100", active=True)
        battle = SimpleNamespace(
            battle_tag="battle-gen1randombattle-threat-ko",
            turn=5,
            active_pokemon=tauros,
            opponent_active_pokemon=alakazam,
            available_moves=[tauros.moves["bodyslam"]],
            available_switches=[],
            team={"p1: Tauros": tauros},
            opponent_team={"p2: Alakazam": alakazam},
            force_switch=False,
            max_team_size=6,
        )
        state = extract_battle_state(battle)
        self.assertGreater(state.opp_max_expected_damage, 0.25)
        self.assertTrue(state.opp_can_ko_me)


class TestBattleHistoryTrackerAndV4State(unittest.TestCase):
    def test_sleep_toxic_switch_reset_consecutive_switches_and_idempotency(self) -> None:
        tracker = BattleHistoryTracker(max_battles=16)
        snorlax = _make_gen1_pokemon(
            "snorlax", move_ids=["bodyslam", "rest"], hp="100/100", active=True, status=Status.SLP
        )
        chansey = _make_gen1_pokemon(
            "chansey", move_ids=["softboiled", "thunderwave"], hp="100/100", status=Status.TOX
        )
        opp_gengar = _make_gen1_pokemon(
            "gengar", move_ids=["hypnosis", "thunderbolt"], hp="100/100", active=True, status=Status.SLP
        )

        battle = SimpleNamespace(
            battle_tag="battle-hist-1",
            turn=1,
            active_pokemon=snorlax,
            opponent_active_pokemon=opp_gengar,
            available_moves=list(snorlax.moves.values()),
            available_switches=[chansey],
            team={"p1: Snorlax": snorlax, "p1: Chansey": chansey},
            opponent_team={"p2: Gengar": opp_gengar},
            force_switch=False,
            finished=False,
            max_team_size=6,
        )

        s1 = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s1.my_sleep_turns_norm, 1.0 / 7.0, places=6)
        self.assertAlmostEqual(s1.opp_sleep_turns_norm, 1.0 / 7.0, places=6)
        self.assertEqual(s1.my_toxic_counter_norm, 0.0)
        self.assertEqual(s1.my_consecutive_switches_norm, 0.0)
        self.assertEqual(s1.history, [])
        # Beliefs populated for opponent active Gengar
        self.assertEqual(s1.opponent_active.prob_sleep, 1.0)

        # Idempotent on same turn=1
        s1_dup = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s1_dup.my_sleep_turns_norm, 1.0 / 7.0, places=6)
        self.assertEqual(s1_dup.history, [])

        # Turn 2: both still sleeping; opp status_counter=3 preferred when > 0
        battle.turn = 2
        opp_gengar._status_counter = 3
        s2 = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s2.my_sleep_turns_norm, 2.0 / 7.0, places=6)
        self.assertAlmostEqual(s2.opp_sleep_turns_norm, 3.0 / 7.0, places=6)
        self.assertEqual(len(s2.history), 1)

        # Turn 3: voluntary switch to Chansey (Status.TOX)
        battle.turn = 3
        snorlax._active = False
        chansey._active = True
        battle.active_pokemon = chansey
        battle.available_moves = list(chansey.moves.values())
        battle.available_switches = [snorlax]
        s3 = extract_battle_state(battle, tracker=tracker)
        self.assertEqual(s3.my_sleep_turns_norm, 0.0)
        self.assertAlmostEqual(s3.my_toxic_counter_norm, 1.0 / 6.0, places=6)
        self.assertAlmostEqual(s3.my_consecutive_switches_norm, 1.0 / 6.0, places=6)
        self.assertEqual(s3.history[0].my_was_switch, 1.0)

        # Turn 4: Chansey stays active with TOX -> toxic counter increments, consecutive switches resets
        battle.turn = 4
        s4 = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s4.my_toxic_counter_norm, 2.0 / 6.0, places=6)
        self.assertEqual(s4.my_consecutive_switches_norm, 0.0)

        # Turn 5: switch to Snorlax, Turn 6: switch back to Chansey -> Gen 1 toxic counter resets!
        battle.turn = 5
        chansey._active = False
        snorlax._active = True
        battle.active_pokemon = snorlax
        battle.available_moves = list(snorlax.moves.values())
        battle.available_switches = [chansey]
        s5 = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s5.my_consecutive_switches_norm, 1.0 / 6.0, places=6)

        battle.turn = 6
        snorlax._active = False
        chansey._active = True
        battle.active_pokemon = chansey
        battle.available_moves = list(chansey.moves.values())
        battle.available_switches = [snorlax]
        s6 = extract_battle_state(battle, tracker=tracker)
        self.assertAlmostEqual(s6.my_toxic_counter_norm, 1.0 / 6.0, places=6)
        self.assertAlmostEqual(s6.my_consecutive_switches_norm, 2.0 / 6.0, places=6)

        # Sliding window retains at most 4 turns (t-1 .. t-4)
        self.assertEqual(len(s6.history), 4)
        # Idempotent call on turn 6 must not push a 5th or duplicate entry
        s6_dup = extract_battle_state(battle, tracker=tracker)
        self.assertEqual(s6_dup.history, s6.history)

        # Finished battle triggers auto-cleanup
        battle.finished = True
        extract_battle_state(battle, tracker=tracker)
        self.assertEqual(len(tracker), 0)

    def test_hyperbeam_recharge_and_turn_events_history(self) -> None:
        tracker = BattleHistoryTracker(max_battles=16)
        chansey = _make_gen1_pokemon(
            "chansey", move_ids=["softboiled", "thunderwave"], hp="100/100", active=True
        )
        tauros = _make_gen1_pokemon(
            "tauros", move_ids=["hyperbeam", "bodyslam"], hp="100/100", active=True
        )
        snorlax_bench = _make_gen1_pokemon("snorlax", hp="100/100")

        battle = SimpleNamespace(
            battle_tag="battle-hb-1",
            turn=1,
            active_pokemon=chansey,
            opponent_active_pokemon=tauros,
            available_moves=list(chansey.moves.values()),
            available_switches=[],
            team={"p1: Chansey": chansey},
            opponent_team={"p2: Tauros": tauros, "p2: Snorlax": snorlax_bench},
            force_switch=False,
            finished=False,
            max_team_size=6,
        )

        s1 = extract_battle_state(battle, tracker=tracker)
        self.assertFalse(s1.opp_must_recharge)
        # Opponent bench Snorlax gets 6 bench beliefs
        self.assertEqual(len(s1.opponent_bench), 1)
        self.assertGreater(s1.opponent_bench[0].prob_para, 0.0)

        # Turn 2: Tauros uses Hyper Beam without KOing Chansey (60% damage) and Chansey uses Thunder Wave
        battle.turn = 2
        chansey.set_hp("40/100")
        tauros._moves["hyperbeam"]._is_last_used = True
        tauros._moves["hyperbeam"]._current_pp -= 1
        tauros._status = Status.PAR
        chansey._moves["thunderwave"]._is_last_used = True
        chansey._moves["thunderwave"]._current_pp -= 1

        s2 = extract_battle_state(battle, tracker=tracker)
        self.assertTrue(s2.opp_must_recharge)
        h2 = s2.history[0]
        self.assertEqual(h2.exists, 1.0)
        self.assertEqual(h2.my_used_status, 1.0)
        self.assertEqual(h2.status_inflicted_event, 1.0)
        self.assertAlmostEqual(h2.opp_dmg_dealt_frac, 0.6, places=5)

        # Turn 3: Tauros recharged (no PP drop on hyperbeam, no KO) & Chansey used Soft-Boiled
        battle.turn = 3
        chansey.set_hp("90/100")
        chansey._moves["thunderwave"]._is_last_used = False
        chansey._moves["softboiled"]._is_last_used = True
        chansey._moves["softboiled"]._current_pp -= 1
        s3 = extract_battle_state(battle, tracker=tracker)
        self.assertFalse(s3.opp_must_recharge)
        self.assertEqual(s3.history[0].my_used_recovery, 1.0)

        # Turn 4: Tauros uses Hyper Beam AND KOs Chansey -> must NOT recharge
        battle.turn = 4
        chansey.set_hp("0/100")
        chansey._status = Status.FNT
        tauros._moves["hyperbeam"]._current_pp -= 1
        s4 = extract_battle_state(battle, tracker=tracker)
        self.assertFalse(s4.opp_must_recharge)
        self.assertEqual(s4.history[0].my_fainted_event, 1.0)

        # Explicit must_recharge attribute on opp_active is respected
        tauros._must_recharge = True
        battle.turn = 5
        chansey_fresh = _make_gen1_pokemon("starmie", hp="100/100", active=True)
        battle.active_pokemon = chansey_fresh
        battle.team["p1: Starmie"] = chansey_fresh
        s5 = extract_battle_state(battle, tracker=tracker)
        self.assertTrue(s5.opp_must_recharge)

        # LRU eviction check
        small_tracker = BattleHistoryTracker(max_battles=2)
        for idx in range(3):
            b = SimpleNamespace(
                battle_tag=f"lru-{idx}",
                turn=1,
                active_pokemon=chansey_fresh,
                opponent_active_pokemon=tauros,
                available_moves=[],
                available_switches=[],
                team={"p1: Starmie": chansey_fresh},
                opponent_team={"p2: Tauros": tauros},
                force_switch=False,
                finished=False,
                max_team_size=6,
            )
            extract_battle_state(b, tracker=small_tracker)
        self.assertEqual(len(small_tracker), 2)
        cleanup_battle_history("non-existent-tag")

    def test_gen1_exact_crit_physics_speed_boosts_burn_screens_and_explosion(self) -> None:
        from poke_harness.core.gen1_physics import estimate_move_damage_core, estimate_move_damage_from_pokemon

        slash = Move("slash", gen=1)
        bodyslam = Move("bodyslam", gen=1)
        explosion = Move("explosion", gen=1)
        seismictoss = Move("seismictoss", gen=1)

        chansey = _make_gen1_pokemon("chansey", hp="100/100", active=True, level=80)
        def_max_hp = est_max_hp(chansey.base_stats["hp"], 80)

        # 1. Speed scaling on regular move: Electrode (140 spe) > Tauros (110 spe) > Snorlax (30 spe)
        electrode = _make_gen1_pokemon("electrode", hp="100/100", active=True, level=80)
        dmg_fast = estimate_move_damage_core(
            bodyslam,
            electrode,
            chansey,
            attacker_level=80,
            attacker_base_atk=100,
            attacker_base_spa=100,
            attacker_boosts={},
            attacker_status=None,
            defender_level=80,
            defender_base_hp=chansey.base_stats["hp"],
            defender_base_def=chansey.base_stats["def"],
            defender_base_spd=chansey.base_stats["spd"],
            defender_boosts={},
            defender_hp_fraction=1.0,
            defender_has_reflect=False,
            defender_has_light_screen=False,
            attacker_base_speed=140,
        )
        dmg_slow = estimate_move_damage_core(
            bodyslam,
            electrode,
            chansey,
            attacker_level=80,
            attacker_base_atk=100,
            attacker_base_spa=100,
            attacker_boosts={},
            attacker_status=None,
            defender_level=80,
            defender_base_hp=chansey.base_stats["hp"],
            defender_base_def=chansey.base_stats["def"],
            defender_base_spd=chansey.base_stats["spd"],
            defender_boosts={},
            defender_hp_fraction=1.0,
            defender_has_reflect=False,
            defender_has_light_screen=False,
            attacker_base_speed=30,
        )
        self.assertGreater(dmg_fast, dmg_slow)

        # Exact weighted formula verification for Snorlax (spe=30 -> base_t=15 -> p=15/256)
        unboosted_atk = est_stat(100, 80)
        unboosted_def = est_stat(chansey.base_stats["def"], 80)
        norm_raw = (((2.0 * 80 / 5.0 + 2.0) * 85.0 * (unboosted_atk / unboosted_def)) / 50.0 + 2.0)
        crit_raw = (((2.0 * 160 / 5.0 + 2.0) * 85.0 * (unboosted_atk / unboosted_def)) / 50.0 + 2.0)
        p_slow = 15.0 / 256.0
        expected_slow = ((1.0 - p_slow) * norm_raw + p_slow * crit_raw) / def_max_hp
        self.assertAlmostEqual(dmg_slow, expected_slow, places=6)

        # 2. Fast Slash (spe=110 -> base_t=55 -> crit_prob = 255/256):
        # Crits ignore BOTH attacker +6 boost AND defender +6 boost AND Burn AND Reflect!
        tauros_boosted = _make_gen1_pokemon(
            "tauros", move_ids=["slash"], hp="100/100", active=True, status=Status.BRN, level=80
        )
        tauros_boosted._boosts["atk"] = 6
        chansey_boosted = _make_gen1_pokemon("chansey", hp="100/100", active=True, level=80)
        chansey_boosted._boosts["def"] = 6
        chansey_boosted._effects = {Effect.REFLECT: 1}

        tauros_clean = _make_gen1_pokemon(
            "tauros", move_ids=["slash"], hp="100/100", active=True, level=80
        )
        slash_boosted_burned = estimate_move_damage_from_pokemon(
            slash, tauros_boosted, chansey_boosted
        )
        slash_clean = estimate_move_damage_from_pokemon(slash, tauros_clean, chansey)
        # Because 255/256 crits ignore +6/+6/BRN/Reflect, boosted+burned+reflect is within 1% of clean!
        self.assertAlmostEqual(slash_boosted_burned, slash_clean, delta=0.01)

        # Compare against slow Parasect (spe=30 -> base_t=15 -> high-crit p=120/256, normal p=136/256):
        # On normal hits (136/256), attacker +6 vs unboosted def boosts normal_dmg substantially.
        parasect_atk6 = _make_gen1_pokemon("parasect", move_ids=["slash"], active=True, level=80)
        parasect_atk6._boosts["atk"] = 6
        parasect_clean = _make_gen1_pokemon("parasect", move_ids=["slash"], active=True, level=80)
        self.assertGreater(
            estimate_move_damage_from_pokemon(slash, parasect_atk6, chansey),
            estimate_move_damage_from_pokemon(slash, parasect_clean, chansey) * 1.3,
        )

        # 3. Explosion still halves unboosted_def on crit
        golem = _make_gen1_pokemon("golem", move_ids=["explosion"], active=True, level=80)
        snorlax_def = _make_gen1_pokemon("snorlax", hp="100/100", active=True, level=80)
        snorlax_max_hp = est_max_hp(snorlax_def.base_stats["hp"], 80)
        exp_atk = est_stat(golem.base_stats["atk"], 80)
        exp_def_half = est_stat(snorlax_def.base_stats["def"], 80) * 0.5
        exp_p = (golem.base_stats["spe"] // 2) / 256.0
        exp_norm = ((2.0 * 80 / 5.0 + 2.0) * 170.0 * (exp_atk / exp_def_half) / 50.0 + 2.0)
        exp_crit = ((2.0 * 160 / 5.0 + 2.0) * 170.0 * (exp_atk / exp_def_half) / 50.0 + 2.0)
        expected_exp = min(1.0, ((1.0 - exp_p) * exp_norm + exp_p * exp_crit) / snorlax_max_hp)
        self.assertAlmostEqual(
            estimate_move_damage_from_pokemon(explosion, golem, snorlax_def),
            expected_exp,
            places=6,
        )

        # 4. Fixed-damage moves ignore attacker_base_speed / crits
        self.assertAlmostEqual(
            estimate_move_damage_core(
                seismictoss,
                electrode,
                chansey,
                attacker_level=80,
                attacker_base_atk=100,
                attacker_base_spa=100,
                attacker_boosts={},
                attacker_status=None,
                defender_level=80,
                defender_base_hp=chansey.base_stats["hp"],
                defender_base_def=chansey.base_stats["def"],
                defender_base_spd=chansey.base_stats["spd"],
                defender_boosts={},
                defender_hp_fraction=1.0,
                defender_has_reflect=False,
                defender_has_light_screen=False,
                attacker_base_speed=200,
            ),
            80.0 / def_max_hp,
            places=6,
        )

    def test_v5_tactical_move_and_bench_features(self) -> None:
        # 1. status_move_blocked: already statused, Sleep Clause, thunderwave vs Ground, rest NOT blocked,
        #    stunspore/sleeppowder vs Grass NOT blocked, glare vs Ghost NOT blocked, toxic vs Poison blocked
        def _extract_moves(
            my_species: str,
            move_ids: list[str],
            opp_species: str,
            *,
            opp_status: Status | None = None,
            opp_bench_sleep: bool = False,
            my_hp: str = "100/100",
            opp_moves: list[str] | None = None,
        ):
            b = Battle(
                f"battle-v5-{my_species}-{opp_species}",
                "player1",
                logging.getLogger("test_state"),
                gen=1,
            )
            my_act = _make_gen1_pokemon(my_species, move_ids=move_ids, hp=my_hp, active=True)
            opp_act = _make_gen1_pokemon(
                opp_species, move_ids=opp_moves, hp="100/100", active=True, status=opp_status
            )
            b._team = {"p1: My": my_act}
            b._available_moves = list(my_act.moves.values())
            b._available_switches = []
            b._opponent_team = {"p2: Opp": opp_act}
            if opp_bench_sleep:
                opp_slp = _make_gen1_pokemon("snorlax", hp="80/100", status=Status.SLP)
                b._opponent_team["p2: Snorlax"] = opp_slp
            st = extract_battle_state(b)
            return {m.id: m for m in st.my_moves}, st

        # Already statused opponent -> thunderwave, sleeppowder, toxic blocked, rest NOT blocked
        moves_par, _ = _extract_moves(
            "chansey",
            ["thunderwave", "sleeppowder", "toxic", "rest"],
            "tauros",
            opp_status=Status.PAR,
            my_hp="40/100",
        )
        self.assertTrue(moves_par["thunderwave"].status_move_blocked)
        self.assertTrue(moves_par["sleeppowder"].status_move_blocked)
        self.assertTrue(moves_par["toxic"].status_move_blocked)
        self.assertFalse(moves_par["rest"].status_move_blocked)

        # Sleep Clause -> sleeppowder blocked, thunderwave NOT blocked, rest NOT blocked
        moves_slp, _ = _extract_moves(
            "exeggutor",
            ["sleeppowder", "thunderwave", "rest"],
            "tauros",
            opp_bench_sleep=True,
            my_hp="50/100",
        )
        self.assertTrue(moves_slp["sleeppowder"].status_move_blocked)
        self.assertFalse(moves_slp["thunderwave"].status_move_blocked)
        self.assertFalse(moves_slp["rest"].status_move_blocked)

        # Type immunities in Gen 1:
        # - thunderwave vs Ground (rhydon) -> blocked
        # - stunspore & sleeppowder vs Grass (victreebel) -> NOT blocked in Gen 1
        # - glare vs Ghost (gengar) -> NOT blocked in Gen 1
        # - toxic & poisonpowder vs Poison (gengar) -> blocked
        moves_gnd, _ = _extract_moves("jolteon", ["thunderwave"], "rhydon")
        self.assertTrue(moves_gnd["thunderwave"].status_move_blocked)

        moves_grass, _ = _extract_moves("exeggutor", ["sleeppowder", "stunspore"], "victreebel")
        self.assertFalse(moves_grass["sleeppowder"].status_move_blocked)
        self.assertFalse(moves_grass["stunspore"].status_move_blocked)

        moves_ghost, _ = _extract_moves("arbok", ["glare", "toxic", "poisonpowder"], "gengar")
        self.assertFalse(moves_ghost["glare"].status_move_blocked)
        self.assertTrue(moves_ghost["toxic"].status_move_blocked)
        self.assertTrue(moves_ghost["poisonpowder"].status_move_blocked)

        # 2. heal_net_gain & is_partial_trap
        # Chansey at 90% HP vs Tauros -> heal_amount=0.10 < threat -> heal_net_gain == 0.0
        moves_hi, _ = _extract_moves(
            "chansey",
            ["softboiled", "wrap"],
            "tauros",
            my_hp="90/100",
            opp_moves=["bodyslam"],
        )
        self.assertAlmostEqual(moves_hi["softboiled"].heal_net_gain, 0.0)
        self.assertTrue(moves_hi["wrap"].is_partial_trap)
        self.assertFalse(moves_hi["softboiled"].is_partial_trap)

        # Chansey at 30% HP vs Chansey (with weak seismic toss ~25% dmg) -> heal_amount=0.50 > threat -> positive
        moves_lo, st_lo = _extract_moves(
            "chansey",
            ["softboiled", "rest", "clamp", "firespin", "bind"],
            "chansey",
            my_hp="30/100",
            opp_moves=["seismictoss", "softboiled", "thunderwave", "icebeam"],
        )
        self.assertGreater(moves_lo["softboiled"].heal_net_gain, 0.1)
        self.assertGreater(moves_lo["rest"].heal_net_gain, moves_lo["softboiled"].heal_net_gain)
        self.assertAlmostEqual(
            moves_lo["softboiled"].heal_net_gain,
            max(0.0, 0.5 - max(st_lo.opp_max_expected_damage, st_lo.opponent_active.expected_unrevealed_max_dmg)),
            places=5,
        )
        self.assertTrue(moves_lo["clamp"].is_partial_trap)
        self.assertTrue(moves_lo["firespin"].is_partial_trap)
        self.assertTrue(moves_lo["bind"].is_partial_trap)

        # 3. Bench tactical features: opp_expected_damage_vs_bench, bench_max_expected_damage_vs_opp, bench_is_safe_pivot
        b_bench = Battle("battle-v5-bench", "player1", logging.getLogger("test_state"), gen=1)
        my_act = _make_gen1_pokemon("tauros", move_ids=["bodyslam"], hp="50/100", active=True)
        # Safe pivot: Golem (Rock/Ground) vs Zapdos (Electric/Flying with Thunderbolt/DrillPeck)
        golem_safe = _make_gen1_pokemon(
            "golem", move_ids=["rockslide", "earthquake"], hp="100/100"
        )
        # Unsafe pivot: Gyarados (4x weak to Thunderbolt) at 60% HP
        gyarados_unsafe = _make_gen1_pokemon(
            "gyarados", move_ids=["hydropump", "bodyslam"], hp="60/100"
        )
        # Sleeping bench mon -> never safe pivot even at 100% HP
        snorlax_slp = _make_gen1_pokemon(
            "snorlax", move_ids=["bodyslam"], hp="100/100", status=Status.SLP
        )
        # Fainted bench mon -> 0.0 damages, False safe pivot
        jynx_fnt = _make_gen1_pokemon(
            "jynx", move_ids=["blizzard"], hp="0/100", status=Status.FNT
        )
        opp_zapdos = _make_gen1_pokemon(
            "zapdos",
            move_ids=["thunderbolt", "drillpeck", "thunderwave", "agility"],
            hp="100/100",
            active=True,
        )
        b_bench._team = {
            "p1: Tauros": my_act,
            "p1: Golem": golem_safe,
            "p1: Gyarados": gyarados_unsafe,
            "p1: Snorlax": snorlax_slp,
            "p1: Jynx": jynx_fnt,
        }
        b_bench._available_moves = list(my_act.moves.values())
        b_bench._available_switches = [golem_safe, gyarados_unsafe, snorlax_slp]
        b_bench._opponent_team = {"p2: Zapdos": opp_zapdos}

        st_bench = extract_battle_state(b_bench)
        by_sp = {p.species: p for p in st_bench.my_bench}

        # Golem resists Drill Peck (0.5x) and is immune to Thunderbolt (0x) -> low opp dmg, high Rock Slide dmg, safe pivot!
        self.assertLess(by_sp["golem"].opp_expected_damage_vs_bench, 0.25)
        self.assertGreater(by_sp["golem"].bench_max_expected_damage_vs_opp, 0.4)
        self.assertTrue(by_sp["golem"].bench_is_safe_pivot)

        # Gyarados takes >80% from Thunderbolt -> NOT safe pivot
        self.assertGreater(by_sp["gyarados"].opp_expected_damage_vs_bench, 0.7)
        self.assertFalse(by_sp["gyarados"].bench_is_safe_pivot)

        # Sleeping Snorlax -> NOT safe pivot
        self.assertFalse(by_sp["snorlax"].bench_is_safe_pivot)

        # Fainted Jynx -> exact 0.0 damages and False safe pivot
        self.assertEqual(by_sp["jynx"].opp_expected_damage_vs_bench, 0.0)
        self.assertEqual(by_sp["jynx"].bench_max_expected_damage_vs_opp, 0.0)
        self.assertFalse(by_sp["jynx"].bench_is_safe_pivot)


if __name__ == "__main__":
    unittest.main()
