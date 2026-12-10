from __future__ import annotations

import logging
import math
import unittest
import unittest.mock

import numpy as np
from poke_env.battle import Battle, Move, Pokemon, Status

from poke_harness.core.features import (
    ACTIVE_FEATURE_DIM,
    ACTIVE_VOLATILE_DIM,
    BENCH_FEAT_DIM,
    BENCH_FEATURE_DIM,
    BENCH_SLOTS,
    BOOST_ORDER,
    CONTEXT_DIM,
    FEATURE_DIM,
    FEATURE_DIM_V2,
    FEATURE_DIM_V3,
    FEATURE_DIM_V4,
    GLOBAL_FEATURE_DIM,
    HISTORY_FEAT_DIM,
    HISTORY_SLOTS,
    MOVE_FEAT_DIM,
    MOVE_FEAT_DIM_V3,
    MOVE_FEATURE_DIM,
    MOVE_SLOTS,
    MY_ACTIVE_MATCHUP_DIM,
    NUM_BENCH_SLOTS,
    NUM_MOVE_SLOTS,
    NUM_OPP_BENCH_SLOTS,
    OPP_ACTIVE_BELIEF_DIM,
    OPP_BENCH_BELIEF_DIM,
    OPP_BENCH_FEAT_DIM,
    OPP_BENCH_FEATURE_DIM,
    OPP_BENCH_SLOTS,
    OPP_THREAT_DIM,
    PRIV_DIM,
    PRIV_FEAT_DIM,
    PRIV_SLOTS,
    STATUS_ORDER,
    encode_battle_state,
    encode_battle_state_for_dim,
    encode_battle_state_v2,
    encode_battle_state_v3,
    encode_battle_state_v4,
    encode_privileged_opponent_team,
)
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    HistoryTurnState,
    MoveInfo,
    OpponentBenchPokemonState,
    extract_battle_state,
)


def _make_active(
    species: str = "alakazam",
    *,
    hp_fraction: float = 1.0,
    status: str | None = None,
    boosts: dict[str, int] | None = None,
    base_speed: int = 120,
    level: int = 80,
) -> ActivePokemonState:
    return ActivePokemonState(
        species=species,
        hp_fraction=hp_fraction,
        types=["psychic"],
        status=status,
        boosts=boosts if boosts is not None else {},
        base_speed=base_speed,
        level=level,
    )


def _make_move(
    move_id: str = "psychic",
    *,
    category: str = "special",
    base_power: int = 90,
    accuracy: float = 1.0,
    type_multiplier: float = 1.0,
    is_stab: bool = True,
) -> MoveInfo:
    return MoveInfo(
        id=move_id,
        type="psychic",
        category=category,  # type: ignore[arg-type]
        base_power=base_power,
        accuracy=accuracy,
        type_multiplier=type_multiplier,
        is_stab=is_stab,
    )


def _make_bench(
    species: str = "snorlax",
    *,
    hp_fraction: float = 1.0,
    fainted: bool = False,
    offensive_multiplier: float = 1.0,
    defensive_multiplier: float = 1.0,
    can_switch: bool = True,
) -> BenchPokemonState:
    return BenchPokemonState(
        species=species,
        hp_fraction=hp_fraction,
        types=["normal"],
        status=None,
        fainted=fainted,
        offensive_multiplier=offensive_multiplier,
        defensive_multiplier=defensive_multiplier,
        can_switch=can_switch,
    )


class TestEncodeBattleState(unittest.TestCase):
    def test_dtype_and_shape(self) -> None:
        self.assertEqual(FEATURE_DIM, 351)
        self.assertEqual(FEATURE_DIM_V4, 324)
        self.assertEqual(FEATURE_DIM_V3, 233)
        self.assertEqual(FEATURE_DIM_V2, 156)
        self.assertEqual(
            CONTEXT_DIM
            + MOVE_SLOTS * MOVE_FEAT_DIM
            + BENCH_SLOTS * BENCH_FEAT_DIM
            + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
            + HISTORY_SLOTS * HISTORY_FEAT_DIM,
            FEATURE_DIM,
        )
        state = BattleState(
            turn=1,
            my_active=_make_active(),
            my_moves=[_make_move()],
            my_bench=[_make_bench()],
            opponent_active=_make_active("gyarados", base_speed=81),
            opponent_remaining_pokemon=6,
            force_switch=False,
        )
        vec = encode_battle_state(state)
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(vec.shape, (FEATURE_DIM,))

    def test_padding_for_moves_and_bench_is_exact_zero(self) -> None:
        full_state = BattleState(
            turn=5,
            my_active=_make_active(),
            my_moves=[_make_move(f"move{i}") for i in range(NUM_MOVE_SLOTS)],
            my_bench=[_make_bench(f"bench{i}") for i in range(NUM_BENCH_SLOTS)],
            opponent_active=_make_active("gyarados", base_speed=81),
            opponent_remaining_pokemon=6,
            force_switch=False,
        )
        sparse_state = BattleState(
            turn=5,
            my_active=_make_active(),
            my_moves=[_make_move("move0")],
            my_bench=[],
            opponent_active=_make_active("gyarados", base_speed=81),
            opponent_remaining_pokemon=6,
            force_switch=False,
        )

        full_vec = encode_battle_state(full_state)
        sparse_vec = encode_battle_state(sparse_state)

        self.assertEqual(full_vec.shape, (FEATURE_DIM,))
        self.assertEqual(sparse_vec.shape, (FEATURE_DIM,))

        moves_start = CONTEXT_DIM
        bench_start = moves_start + NUM_MOVE_SLOTS * MOVE_FEATURE_DIM
        opp_bench_start = bench_start + NUM_BENCH_SLOTS * BENCH_FEATURE_DIM
        history_start = opp_bench_start + NUM_OPP_BENCH_SLOTS * OPP_BENCH_FEATURE_DIM

        # Move slots 1..3 must be exact zeros in sparse_state.
        padded_moves = sparse_vec[moves_start + MOVE_FEATURE_DIM : bench_start]
        self.assertTrue(np.all(padded_moves == 0.0))

        # All 5 bench slots, 5 opp bench slots, and 4 history slots must be exact zeros in sparse_state.
        padded_bench = sparse_vec[bench_start:opp_bench_start]
        self.assertTrue(np.all(padded_bench == 0.0))
        padded_opp_bench = sparse_vec[opp_bench_start:history_start]
        self.assertTrue(np.all(padded_opp_bench == 0.0))
        padded_history = sparse_vec[history_start:]
        self.assertTrue(np.all(padded_history == 0.0))

    def test_extreme_and_non_finite_values_stay_finite_and_in_unit_interval(self) -> None:
        nan_val = float("nan")
        inf_val = float("inf")
        ninf_val = float("-inf")

        state = BattleState.model_construct(
            turn=250,
            my_active=ActivePokemonState.model_construct(
                species="mewtwo",
                hp_fraction=nan_val,
                types=["psychic"],
                status="TOX",
                boosts={"atk": -6, "def": 6, "spa": -12, "spd": 12, "spe": 0},
                base_speed=255,
            ),
            my_moves=[
                MoveInfo.model_construct(
                    id="hyperbeam",
                    type="normal",
                    category="physical",
                    base_power=250,
                    accuracy=inf_val,
                    type_multiplier=8.0,
                    is_stab=True,
                ),
                MoveInfo.model_construct(
                    id="broken",
                    type="normal",
                    category="status",
                    base_power=-50,
                    accuracy=ninf_val,
                    type_multiplier=nan_val,
                    is_stab=False,
                ),
            ],
            my_bench=[
                BenchPokemonState.model_construct(
                    species="chansey",
                    hp_fraction=1.5,
                    types=["normal"],
                    status=None,
                    fainted=False,
                    offensive_multiplier=inf_val,
                    defensive_multiplier=nan_val,
                    can_switch=True,
                )
            ],
            opponent_active=ActivePokemonState.model_construct(
                species="snorlax",
                hp_fraction=-0.5,
                types=["normal"],
                status=None,
                boosts={},
                base_speed=30,
            ),
            opponent_remaining_pokemon=10,
            force_switch=True,
        )

        vec = encode_battle_state(state)
        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(vec.shape, (FEATURE_DIM,))
        self.assertTrue(bool(np.all(np.isfinite(vec))))
        self.assertTrue(bool(np.all((vec >= 0.0) & (vec <= 1.0))))
        self.assertFalse(math.isnan(float(vec[0])))

    def test_expected_feature_positions_for_status_force_switch_boosts_and_multiplier(
        self,
    ) -> None:
        base_state = BattleState(
            turn=20,
            my_active=_make_active(status="par", boosts={"atk": 0, "spe": 0}),
            my_moves=[_make_move(type_multiplier=0.5, accuracy=100.0)],
            my_bench=[],
            opponent_active=_make_active("golem", status="slp", boosts={"def": -6}),
            opponent_remaining_pokemon=4,
            force_switch=False,
        )
        alt_state = BattleState(
            turn=20,
            my_active=_make_active(status="tox", boosts={"atk": 6, "spe": -6}),
            my_moves=[_make_move(type_multiplier=4.0, accuracy=100.0)],
            my_bench=[],
            opponent_active=_make_active("golem", status="slp", boosts={"def": 6}),
            opponent_remaining_pokemon=4,
            force_switch=True,
        )

        v_base = encode_battle_state(base_state)
        v_alt = encode_battle_state(alt_state)

        # Global: force_switch at index 0
        self.assertAlmostEqual(float(v_base[0]), 0.0)
        self.assertAlmostEqual(float(v_alt[0]), 1.0)

        # My active status: starts at GLOBAL_FEATURE_DIM + 2
        my_status_start = GLOBAL_FEATURE_DIM + 2
        par_idx = my_status_start + STATUS_ORDER.index("PAR")
        psn_idx = my_status_start + STATUS_ORDER.index("PSN")
        self.assertAlmostEqual(float(v_base[par_idx]), 1.0)
        self.assertAlmostEqual(float(v_base[psn_idx]), 0.0)
        self.assertAlmostEqual(float(v_alt[par_idx]), 0.0)
        self.assertAlmostEqual(float(v_alt[psn_idx]), 1.0)  # tox -> PSN

        # Opponent active status: SLP
        opp_active_start = (
            GLOBAL_FEATURE_DIM
            + ACTIVE_FEATURE_DIM
            + MY_ACTIVE_MATCHUP_DIM
            + ACTIVE_VOLATILE_DIM
            + OPP_THREAT_DIM
        )
        opp_status_start = opp_active_start + 2
        slp_idx = opp_status_start + STATUS_ORDER.index("SLP")
        self.assertAlmostEqual(float(v_base[slp_idx]), 1.0)

        # My active boosts: starts at GLOBAL_FEATURE_DIM + 7
        my_boost_start = GLOBAL_FEATURE_DIM + 2 + len(STATUS_ORDER)
        atk_idx = my_boost_start + BOOST_ORDER.index("atk")
        spe_idx = my_boost_start + BOOST_ORDER.index("spe")
        self.assertAlmostEqual(float(v_base[atk_idx]), 0.5)
        self.assertAlmostEqual(float(v_base[spe_idx]), 0.5)
        self.assertAlmostEqual(float(v_alt[atk_idx]), 1.0)
        self.assertAlmostEqual(float(v_alt[spe_idx]), 0.0)

        # Opponent def boost
        opp_boost_start = opp_active_start + 2 + len(STATUS_ORDER)
        opp_def_idx = opp_boost_start + BOOST_ORDER.index("def")
        self.assertAlmostEqual(float(v_base[opp_def_idx]), 0.0)
        self.assertAlmostEqual(float(v_alt[opp_def_idx]), 1.0)

        # Move 0 type_multiplier at moves_start + 3, accuracy at moves_start + 2
        moves_start = CONTEXT_DIM
        self.assertAlmostEqual(float(v_base[moves_start + 2]), 1.0)
        self.assertAlmostEqual(float(v_base[moves_start + 3]), 0.5 / 4.0)
        self.assertAlmostEqual(float(v_alt[moves_start + 3]), 1.0)

    def test_integration_with_extract_battle_state(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-42",
            "player1",
            logging.getLogger("test_features"),
            gen=1,
        )
        my_active = Pokemon(gen=1, species="jolteon")
        for move_id in ("thunderbolt", "thunderwave"):
            my_active._moves[move_id] = Move(move_id, gen=1)
        my_active.set_hp("100/100")
        my_active._active = True

        bench_mon = Pokemon(gen=1, species="snorlax")
        bench_mon._moves["bodyslam"] = Move("bodyslam", gen=1)
        bench_mon.set_hp("80/100")
        bench_mon._status = Status.PAR

        opp_active = Pokemon(gen=1, species="gyarados")
        opp_active.set_hp("50/100")
        opp_active._active = True

        battle._turn = 3
        battle._team = {"p1: Jolteon": my_active, "p1: Snorlax": bench_mon}
        battle._available_moves = list(my_active.moves.values())
        battle._available_switches = [bench_mon]
        battle._opponent_team = {"p2: Gyarados": opp_active}

        state = extract_battle_state(battle)
        vec = encode_battle_state(state)

        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(vec.shape, (FEATURE_DIM,))
        self.assertTrue(bool(np.all(np.isfinite(vec))))
        self.assertTrue(bool(np.all((vec >= 0.0) & (vec <= 1.0))))

        # Thunderbolt (Electric) vs Gyarados (Water/Flying) -> 4x -> 1.0
        moves_start = CONTEXT_DIM
        self.assertAlmostEqual(float(vec[moves_start]), 1.0)
        self.assertAlmostEqual(float(vec[moves_start + 3]), 1.0)
        self.assertAlmostEqual(float(vec[moves_start + 4]), 1.0)  # STAB

    def test_tactical_move_flags_produce_distinct_feature_vectors(self) -> None:
        def _vec_for_move(move_id: str) -> np.ndarray:
            battle = Battle(
                f"battle-gen1randombattle-{move_id}",
                "player1",
                logging.getLogger("test_features"),
                gen=1,
            )
            my_active = Pokemon(gen=1, species="mew")
            my_active._moves[move_id] = Move(move_id, gen=1)
            my_active.set_hp("100/100")
            my_active._active = True

            opp_active = Pokemon(gen=1, species="snorlax")
            opp_active.set_hp("100/100")
            opp_active._active = True

            battle._team = {"p1: Mew": my_active}
            battle._available_moves = list(my_active.moves.values())
            battle._available_switches = []
            battle._opponent_team = {"p2: Snorlax": opp_active}
            return encode_battle_state(extract_battle_state(battle))

        moves_start = CONTEXT_DIM
        v_sleep = _vec_for_move("sleeppowder")
        v_rest = _vec_for_move("rest")
        v_twave = _vec_for_move("thunderwave")
        v_toxic = _vec_for_move("toxic")
        v_sd = _vec_for_move("swordsdance")
        v_qa = _vec_for_move("quickattack")

        # Distinct feature vectors across all tactical move categories
        self.assertEqual(float(v_sleep[moves_start + 8]), 1.0)
        self.assertEqual(float(v_rest[moves_start + 8]), 0.0)
        self.assertEqual(float(v_rest[moves_start + 11]), 1.0)
        self.assertEqual(float(v_twave[moves_start + 9]), 1.0)
        self.assertEqual(float(v_toxic[moves_start + 10]), 1.0)
        self.assertEqual(float(v_sd[moves_start + 12]), 1.0)
        self.assertEqual(float(v_qa[moves_start + 13]), 1.0)
        self.assertGreater(float(v_qa[moves_start + 14]), 0.0)
        self.assertEqual(float(v_sd[moves_start + 14]), 0.0)

    def test_v2_level_move_and_bench_feature_positions(self) -> None:
        my_active = _make_active("golem", level=74)
        opp_active = _make_active("chansey", level=68)
        move = MoveInfo(
            id="explosion",
            type="normal",
            category="physical",
            base_power=170,
            accuracy=1.0,
            type_multiplier=1.0,
            is_stab=False,
            expected_damage=0.85,
            is_self_ko=True,
            kills_opponent=True,
            accuracy_weighted_damage=0.72,
        )
        bench = BenchPokemonState(
            species="jolteon",
            hp_fraction=0.9,
            types=["electric"],
            status="slp",
            fainted=False,
            offensive_multiplier=1.0,
            defensive_multiplier=1.0,
            can_switch=True,
            bench_outspeeds=1.0,
            is_incapacitated=True,
            is_paralyzed=False,
        )
        state = BattleState(
            turn=3,
            my_active=my_active,
            my_moves=[move],
            my_bench=[bench],
            opponent_active=opp_active,
            opponent_remaining_pokemon=5,
            force_switch=False,
        )
        vec = encode_battle_state(state)
        self.assertAlmostEqual(float(vec[GLOBAL_FEATURE_DIM + 17]), 0.74, places=6)
        opp_level_idx = (
            GLOBAL_FEATURE_DIM
            + ACTIVE_FEATURE_DIM
            + MY_ACTIVE_MATCHUP_DIM
            + ACTIVE_VOLATILE_DIM
            + OPP_THREAT_DIM
            + 17
        )
        self.assertAlmostEqual(float(vec[opp_level_idx]), 0.68, places=6)

        moves_start = CONTEXT_DIM
        self.assertEqual(float(vec[moves_start + 15]), 1.0)
        self.assertEqual(float(vec[moves_start + 16]), 1.0)
        self.assertAlmostEqual(float(vec[moves_start + 17]), 0.72, places=6)
        self.assertAlmostEqual(float(vec[moves_start + 18]), 1.0, places=6)

        bench_start = moves_start + NUM_MOVE_SLOTS * MOVE_FEATURE_DIM
        self.assertEqual(float(vec[bench_start + 5]), 1.0)
        self.assertEqual(float(vec[bench_start + 6]), 1.0)
        self.assertEqual(float(vec[bench_start + 7]), 0.0)
        self.assertEqual(float(vec[bench_start + 8]), 0.0)

    def test_v2_encoder_and_for_dim_dispatcher(self) -> None:
        my_act = _make_active()
        my_act = my_act.model_copy(update={"has_reflect": True, "has_substitute": True})
        opp_act = _make_active("chansey")
        opp_act = opp_act.model_copy(update={"has_light_screen": True})
        mv = _make_move().model_copy(update={"pp_fraction": 0.5})
        state = BattleState(
            turn=10,
            my_active=my_act,
            my_moves=[mv],
            my_bench=[_make_bench()],
            opponent_active=opp_act,
            opponent_remaining_pokemon=4,
            force_switch=False,
            opponent_has_freeze=True,
            opp_unrevealed_count=3,
            opp_max_expected_damage=0.65,
            opp_can_ko_me=False,
            opp_has_revealed_recovery=True,
            opp_has_revealed_status=True,
            opponent_bench=[
                OpponentBenchPokemonState(
                    species="starmie",
                    hp_fraction=0.75,
                    is_fainted=False,
                    is_incapacitated=False,
                    is_paralyzed=True,
                    level=74,
                    base_speed=115,
                    base_hp=60,
                    offensive_vs_my_active=2.0,
                    defensive_vs_my_active=0.5,
                )
            ],
        )

        v2 = encode_battle_state_v2(state)
        self.assertEqual(v2.dtype, np.float32)
        self.assertEqual(v2.shape, (FEATURE_DIM_V2,))
        self.assertTrue(bool(np.all(np.isfinite(v2))))
        self.assertTrue(bool(np.all((v2 >= 0.0) & (v2 <= 1.0))))

        v2_dispatch = encode_battle_state_for_dim(state, FEATURE_DIM_V2)
        self.assertTrue(np.array_equal(v2, v2_dispatch))

        v3 = encode_battle_state(state)
        v3_dispatch = encode_battle_state_for_dim(state, FEATURE_DIM)
        self.assertTrue(np.array_equal(v3, v3_dispatch))

        with self.assertRaises(ValueError):
            encode_battle_state_for_dim(state, 999)

        # Verify v3 new feature slots
        self.assertEqual(float(v3[6]), 1.0)
        self.assertAlmostEqual(float(v3[7]), 0.5, places=6)
        my_vol_start = GLOBAL_FEATURE_DIM + ACTIVE_FEATURE_DIM + MY_ACTIVE_MATCHUP_DIM
        self.assertEqual(float(v3[my_vol_start + 0]), 1.0)  # has_substitute
        self.assertEqual(float(v3[my_vol_start + 4]), 1.0)  # has_reflect
        opp_threat_start = my_vol_start + ACTIVE_VOLATILE_DIM
        self.assertAlmostEqual(float(v3[opp_threat_start + 0]), 0.65, places=6)
        self.assertEqual(float(v3[opp_threat_start + 1]), 0.0)
        self.assertEqual(float(v3[opp_threat_start + 2]), 1.0)
        self.assertEqual(float(v3[opp_threat_start + 3]), 1.0)

        moves_start = CONTEXT_DIM
        self.assertAlmostEqual(float(v3[moves_start + 18]), 0.5, places=6)

        opp_bench_start = (
            CONTEXT_DIM
            + NUM_MOVE_SLOTS * MOVE_FEATURE_DIM
            + NUM_BENCH_SLOTS * BENCH_FEATURE_DIM
        )
        self.assertEqual(float(v3[opp_bench_start + 0]), 1.0)  # exists
        self.assertAlmostEqual(float(v3[opp_bench_start + 1]), 0.75, places=6)
        self.assertEqual(float(v3[opp_bench_start + 4]), 1.0)  # is_paralyzed
        self.assertAlmostEqual(float(v3[opp_bench_start + 8]), 0.5, places=6)  # 2.0/4.0
        self.assertAlmostEqual(float(v3[opp_bench_start + 9]), 0.125, places=6)  # 0.5/4.0

    def test_encode_privileged_opponent_team_none_and_full_team(self) -> None:
        zeros = encode_privileged_opponent_team(None, None)
        self.assertEqual(zeros.shape, (PRIV_DIM,))
        self.assertEqual(zeros.dtype, np.float32)
        self.assertTrue(np.array_equal(zeros, np.zeros(PRIV_DIM, dtype=np.float32)))

        logger = logging.getLogger("test_features_priv")
        my_battle = Battle("battle-gen1-priv-1", "player1", logger, gen=1)
        opp_battle = Battle("battle-gen1-priv-1", "player2", logger, gen=1)

        my_active = Pokemon(gen=1, species="charizard")
        my_active._active = True
        my_active._moves = {"flamethrower": Move("flamethrower", gen=1)}
        my_battle._team = {"p1: Charizard": my_active}

        # 6 opponent mons: 1 active, 4 alive hidden bench, 1 fainted
        opp_active = Pokemon(gen=1, species="venusaur")
        opp_active._active = True
        opp_active.set_hp("80/100")

        opp_hidden1 = Pokemon(gen=1, species="starmie")
        opp_hidden1.set_hp("100/100")
        opp_hidden1._status = Status.PAR
        opp_hidden1._moves = {"surf": Move("surf", gen=1)}

        opp_hidden2 = Pokemon(gen=1, species="snorlax")
        opp_hidden2.set_hp("50/100")
        opp_hidden2._status = Status.SLP

        opp_hidden3 = Pokemon(gen=1, species="chansey")
        opp_hidden3.set_hp("100/100")

        opp_hidden4 = Pokemon(gen=1, species="alakazam")
        opp_hidden4.set_hp("90/100")

        opp_fainted = Pokemon(gen=1, species="gengar")
        opp_fainted.set_hp("0/100")
        opp_fainted._status = Status.FNT

        # Insert in mixed order to verify deterministic ordering: active -> alive -> fainted
        opp_battle._team = {
            "p2: Gengar": opp_fainted,
            "p2: Starmie": opp_hidden1,
            "p2: Venusaur": opp_active,
            "p2: Snorlax": opp_hidden2,
            "p2: Chansey": opp_hidden3,
            "p2: Alakazam": opp_hidden4,
        }

        priv = encode_privileged_opponent_team(my_battle, opp_battle)
        self.assertEqual(priv.shape, (PRIV_DIM,))
        self.assertEqual(priv.dtype, np.float32)
        self.assertTrue(bool(np.all(np.isfinite(priv))))
        self.assertTrue(bool(np.all((priv >= 0.0) & (priv <= 1.0))))

        # All 6 slots exist
        for slot in range(PRIV_SLOTS):
            self.assertEqual(float(priv[slot * PRIV_FEAT_DIM]), 1.0)

        # Slot 0 must be active (venusaur)
        self.assertEqual(float(priv[5]), 1.0)  # is_active
        self.assertEqual(float(priv[2]), 0.0)  # not fainted
        self.assertAlmostEqual(float(priv[1]), 0.8, places=5)

        # Slot 5 must be fainted (gengar)
        last_off = 5 * PRIV_FEAT_DIM
        self.assertEqual(float(priv[last_off + 2]), 1.0)  # is_fainted
        self.assertEqual(float(priv[last_off + 5]), 0.0)  # not active

        # Slot 1 (starmie) has PAR and Surf (2x vs charizard -> 2.0/4.0 = 0.5)
        s1_off = 1 * PRIV_FEAT_DIM
        self.assertEqual(float(priv[s1_off + 4]), 1.0)  # is_paralyzed
        self.assertAlmostEqual(float(priv[s1_off + 8]), 0.5, places=5)

    def test_v4_temporal_belief_history_blocks_and_v3_dispatch(self) -> None:
        opp_act = _make_active("gengar").model_copy(
            update={
                "prob_sleep": 0.9,
                "prob_para": 0.25,
                "prob_explosion": 0.85,
                "prob_recovery": 0.1,
                "prob_setup": 0.05,
                "prob_freeze_ice": 0.0,
                "expected_unrevealed_max_dmg": 0.62,
            }
        )
        opp_bench_mon = OpponentBenchPokemonState(
            species="chansey",
            hp_fraction=0.9,
            is_fainted=False,
            prob_sleep=0.0,
            prob_para=0.7,
            prob_explosion=0.0,
            prob_recovery=0.95,
            prob_setup=0.1,
            prob_freeze_ice=0.6,
        )
        h_t1 = HistoryTurnState(
            exists=1.0,
            my_was_switch=0.0,
            my_used_status=1.0,
            my_used_recovery=0.0,
            my_dmg_dealt_frac=0.35,
            opp_was_switch=1.0,
            opp_used_status=0.0,
            opp_used_recovery=0.0,
            opp_dmg_dealt_frac=0.15,
            my_fainted_event=0.0,
            opp_fainted_event=0.0,
            status_inflicted_event=1.0,
        )
        state = BattleState(
            turn=14,
            my_active=_make_active(),
            my_moves=[_make_move()],
            my_bench=[_make_bench()],
            opponent_active=opp_act,
            opponent_remaining_pokemon=5,
            force_switch=False,
            opponent_bench=[opp_bench_mon],
            my_sleep_turns_norm=3.0 / 7.0,
            opp_sleep_turns_norm=5.0 / 7.0,
            my_toxic_counter_norm=2.0 / 6.0,
            opp_toxic_counter_norm=4.0 / 6.0,
            opp_must_recharge=True,
            my_consecutive_switches_norm=1.0 / 6.0,
            history=[h_t1],
        )

        v4 = encode_battle_state_v4(state)
        v4_disp = encode_battle_state_for_dim(state, FEATURE_DIM_V4)
        self.assertEqual(v4.shape, (324,))
        self.assertTrue(np.array_equal(v4, v4_disp))
        self.assertTrue(bool(np.all(np.isfinite(v4))))
        self.assertTrue(bool(np.all((v4 >= 0.0) & (v4 <= 1.0))))

        # Global temporal counters [8:14]
        self.assertAlmostEqual(float(v4[8]), 3.0 / 7.0, places=6)
        self.assertAlmostEqual(float(v4[9]), 5.0 / 7.0, places=6)
        self.assertAlmostEqual(float(v4[10]), 2.0 / 6.0, places=6)
        self.assertAlmostEqual(float(v4[11]), 4.0 / 6.0, places=6)
        self.assertEqual(float(v4[12]), 1.0)
        self.assertAlmostEqual(float(v4[13]), 1.0 / 6.0, places=6)

        # Opp active beliefs [CONTEXT_DIM - 7 : CONTEXT_DIM]
        belief_start = CONTEXT_DIM - OPP_ACTIVE_BELIEF_DIM
        self.assertAlmostEqual(float(v4[belief_start + 0]), 0.9, places=6)
        self.assertAlmostEqual(float(v4[belief_start + 2]), 0.85, places=6)
        self.assertAlmostEqual(float(v4[belief_start + 6]), 0.62, places=6)

        # Opp bench beliefs [10:16] of slot 0 (v4 uses 19-dim moves and 9-dim bench)
        opp_bench_start = (
            CONTEXT_DIM
            + MOVE_SLOTS * MOVE_FEAT_DIM_V3
            + BENCH_SLOTS * 9
        )
        self.assertAlmostEqual(float(v4[opp_bench_start + 11]), 0.7, places=6)
        self.assertAlmostEqual(float(v4[opp_bench_start + 13]), 0.95, places=6)
        self.assertAlmostEqual(float(v4[opp_bench_start + 15]), 0.6, places=6)

        # History slot 0 (t-1)
        hist_start = opp_bench_start + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        self.assertEqual(float(v4[hist_start + 0]), 1.0)
        self.assertEqual(float(v4[hist_start + 2]), 1.0)
        self.assertAlmostEqual(float(v4[hist_start + 4]), 0.35, places=6)
        self.assertEqual(float(v4[hist_start + 5]), 1.0)
        self.assertEqual(float(v4[hist_start + 11]), 1.0)
        # Slots 1..3 zero-padded
        self.assertTrue(np.all(v4[hist_start + HISTORY_FEAT_DIM :] == 0.0))

        # v3 dispatcher still returns exact 233-dim vector
        v3 = encode_battle_state_v3(state)
        v3_disp = encode_battle_state_for_dim(state, FEATURE_DIM_V3)
        self.assertEqual(v3.shape, (233,))
        self.assertTrue(np.array_equal(v3, v3_disp))

    def test_v5_tactical_move_and_bench_features_and_351_dispatch(self) -> None:
        mv = _make_move("wrap", category="physical", base_power=15).model_copy(
            update={
                "status_move_blocked": True,
                "heal_net_gain": 0.42,
                "is_partial_trap": True,
            }
        )
        bench = _make_bench("golem").model_copy(
            update={
                "opp_expected_damage_vs_bench": 0.18,
                "bench_max_expected_damage_vs_opp": 0.77,
                "bench_is_safe_pivot": True,
            }
        )
        state = BattleState(
            turn=8,
            my_active=_make_active(),
            my_moves=[mv],
            my_bench=[bench],
            opponent_active=_make_active("zapdos"),
            opponent_remaining_pokemon=5,
            force_switch=False,
        )
        v5 = encode_battle_state(state)
        self.assertEqual(v5.shape, (351,))
        self.assertTrue(np.array_equal(v5, encode_battle_state_for_dim(state, 351)))
        self.assertEqual(encode_battle_state_for_dim(state, 324).shape, (324,))
        self.assertEqual(encode_battle_state_for_dim(state, 233).shape, (233,))
        self.assertEqual(encode_battle_state_for_dim(state, 156).shape, (156,))

        moves_start = CONTEXT_DIM
        self.assertEqual(float(v5[moves_start + 19]), 1.0)
        self.assertAlmostEqual(float(v5[moves_start + 20]), 0.42, places=6)
        self.assertEqual(float(v5[moves_start + 21]), 1.0)

        bench_start = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        self.assertAlmostEqual(float(v5[bench_start + 9]), 0.18, places=6)
        self.assertAlmostEqual(float(v5[bench_start + 10]), 0.77, places=6)
        self.assertEqual(float(v5[bench_start + 11]), 1.0)

    def test_fast_scalar_clamp_matches_np_clip_and_bit_identical_float32(self) -> None:
        from poke_harness.core.features import _clip01, _clip_boost

        for val in (-100.0, -0.5, 0.0, 0.25, 0.9999999, 1.0, 1.5, float("inf"), float("-inf")):
            self.assertEqual(
                np.float32(_clip01(val)).tobytes(),
                np.float32(float(np.clip(val, 0.0, 1.0))).tobytes(),
            )
        self.assertEqual(_clip01(-0.0), 0.0)
        for b in (-20.0, -6.0, -1.0, 0.0, 3.0, 6.0, 20.0, float("inf"), float("-inf")):
            self.assertEqual(
                np.float32(_clip_boost(b)).tobytes(),
                np.float32(float(np.clip(b, -6.0, 6.0))).tobytes(),
            )

        # Verify v2 (156), v3 (233), and v4 (324) produce identical float32 bytes vs np.clip
        act = _make_active(
            "tauros",
            hp_fraction=1.25,
            status="BRN",
            boosts={"atk": 9, "def": -8, "spa": 2, "spd": 0, "spe": -3},
            base_speed=110,
            level=80,
        )
        opp = _make_active(
            "chansey",
            hp_fraction=-0.1,
            status="SLP",
            boosts={"atk": -7, "def": 7},
            base_speed=50,
            level=80,
        )
        mv = _make_move(base_power=120, accuracy=85.0, type_multiplier=2.0).model_copy(
            update={"expected_damage": 1.3, "accuracy_weighted_damage": 0.95, "pp_fraction": 1.2}
        )
        state = BattleState(
            turn=15,
            my_active=act,
            my_moves=[mv],
            my_bench=[_make_bench(hp_fraction=1.1, offensive_multiplier=6.0)],
            opponent_active=opp,
            opponent_remaining_pokemon=5,
            force_switch=False,
        )
        with unittest.mock.patch("poke_harness.core.features._clip01", side_effect=lambda x: float(np.clip(x, 0.0, 1.0))), unittest.mock.patch(
            "poke_harness.core.features._clip_boost", side_effect=lambda x: float(np.clip(x, -6.0, 6.0))
        ):
            ref_v2 = encode_battle_state_for_dim(state, FEATURE_DIM_V2)
            ref_v3 = encode_battle_state_for_dim(state, FEATURE_DIM_V3)
            ref_v4 = encode_battle_state_for_dim(state, FEATURE_DIM_V4)
            ref_v5 = encode_battle_state_for_dim(state, FEATURE_DIM)

        fast_v2 = encode_battle_state_for_dim(state, FEATURE_DIM_V2)
        fast_v3 = encode_battle_state_for_dim(state, FEATURE_DIM_V3)
        fast_v4 = encode_battle_state_for_dim(state, FEATURE_DIM_V4)
        fast_v5 = encode_battle_state_for_dim(state, FEATURE_DIM)
        self.assertEqual(fast_v2.tobytes(), ref_v2.tobytes())
        self.assertEqual(fast_v3.tobytes(), ref_v3.tobytes())
        self.assertEqual(fast_v4.tobytes(), ref_v4.tobytes())
        self.assertEqual(fast_v5.tobytes(), ref_v5.tobytes())
