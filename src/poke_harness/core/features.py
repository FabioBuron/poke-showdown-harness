"""Fixed-size float32 feature encoder for ``BattleState``.

Feature vector layout v5 (``FEATURE_DIM = 351``):
- ``[0:14]``    Global features (``GLOBAL_FEATURE_DIM = 14``):
  - ``0..7``: v3 global features (``force_switch``, ``my_remaining / 6.0``,
    ``opponent_remaining_pokemon / 6.0``, ``min(turn / 100.0, 1.0)``,
    ``opponent_has_sleep``, ``outspeeds``, ``opponent_has_freeze``,
    ``opp_unrevealed_count / 6.0``)
  - ``8..13``: Gen 1 temporal counters (``my_sleep_turns_norm``, ``opp_sleep_turns_norm``,
    ``my_toxic_counter_norm``, ``opp_toxic_counter_norm``, ``opp_must_recharge``,
    ``my_consecutive_switches_norm``)
- ``[14:44]``   My active Pokémon (``18 + 2 + 6 + 4 = 30``)
- ``[44:75]``   Opponent active Pokémon (``18 + 6 + 7 = 31``):
  - ``0..17``: base active features
  - ``18:24``: volatiles/screens
  - ``24:31``: active Gen 1 Randbats Bayesian beliefs (``prob_sleep``, ``prob_para``,
    ``prob_explosion``, ``prob_recovery``, ``prob_setup``, ``prob_freeze_ice``,
    ``expected_unrevealed_max_dmg``)
- ``[75:163]``  My moves (``4 * 22 = 88``; slots ``19..21``: ``status_move_blocked``,
  ``heal_net_gain``, ``is_partial_trap``)
- ``[163:223]`` My bench (``5 * 12 = 60``; slots ``9..11``: ``opp_expected_damage_vs_bench``,
  ``bench_max_expected_damage_vs_opp``, ``bench_is_safe_pivot``)
- ``[223:303]`` Opponent bench (``5 * 16 = 80``):
  - ``0..9``: v3 opponent bench features
  - ``10:16``: opponent bench threat beliefs (``prob_sleep``, ``prob_para``,
    ``prob_explosion``, ``prob_recovery``, ``prob_setup``, ``prob_freeze_ice``)
- ``[303:351]`` Multi-turn sliding window history (``4 * 12 = 48``, ``t-1 .. t-4``):
  - ``exists``, ``my_was_switch``, ``my_used_status``, ``my_used_recovery``,
    ``my_dmg_dealt_frac``, ``opp_was_switch``, ``opp_used_status``,
    ``opp_used_recovery``, ``opp_dmg_dealt_frac``, ``my_fainted_event``,
    ``opp_fainted_event``, ``status_inflicted_event``

Legacy layouts are preserved via ``encode_battle_state_v4`` (``FEATURE_DIM_V4 = 324``),
``encode_battle_state_v3`` (``FEATURE_DIM_V3 = 233``), and ``encode_battle_state_v2``
(``FEATURE_DIM_V2 = 156``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from poke_harness.core.state import (
    HISTORY_FEAT_DIM,
    HISTORY_SLOTS,
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    HistoryTurnState,
    MoveInfo,
    OpponentBenchPokemonState,
)

if TYPE_CHECKING:
    from poke_env.battle import AbstractBattle

STATUS_ORDER: tuple[str, ...] = ("PAR", "SLP", "FRZ", "BRN", "PSN")
BOOST_ORDER: tuple[str, ...] = ("atk", "def", "spa", "spd", "spe")
CATEGORY_ORDER: tuple[str, ...] = ("physical", "special", "status")

NUM_MOVE_SLOTS: int = 4
NUM_BENCH_SLOTS: int = 5
NUM_OPP_BENCH_SLOTS: int = 5

# v2 dimensions
GLOBAL_FEATURE_DIM_V2: int = 6
ACTIVE_FEATURE_DIM: int = 18
MY_ACTIVE_MATCHUP_DIM: int = 2
MOVE_FEAT_DIM_V2: int = 18
BENCH_FEAT_DIM_V2: int = 8
CONTEXT_DIM_V2: int = (
    GLOBAL_FEATURE_DIM_V2
    + ACTIVE_FEATURE_DIM
    + MY_ACTIVE_MATCHUP_DIM
    + ACTIVE_FEATURE_DIM
)
FEATURE_DIM_V2: int = (
    CONTEXT_DIM_V2
    + NUM_MOVE_SLOTS * MOVE_FEAT_DIM_V2
    + NUM_BENCH_SLOTS * BENCH_FEAT_DIM_V2
)

# v3 dimensions (preserved bit-identical)
GLOBAL_FEATURE_DIM_V3: int = 8
ACTIVE_VOLATILE_DIM: int = 6
OPP_THREAT_DIM: int = 4
MOVE_FEAT_DIM_V3: int = 19
BENCH_FEAT_DIM_V3: int = 9
OPP_BENCH_FEATURE_DIM_V3: int = 10
CONTEXT_DIM_V3: int = (
    GLOBAL_FEATURE_DIM_V3
    + (ACTIVE_FEATURE_DIM + MY_ACTIVE_MATCHUP_DIM + ACTIVE_VOLATILE_DIM + OPP_THREAT_DIM)
    + (ACTIVE_FEATURE_DIM + ACTIVE_VOLATILE_DIM)
)
FEATURE_DIM_V3: int = (
    CONTEXT_DIM_V3
    + NUM_MOVE_SLOTS * MOVE_FEAT_DIM_V3
    + NUM_BENCH_SLOTS * BENCH_FEAT_DIM_V3
    + NUM_OPP_BENCH_SLOTS * OPP_BENCH_FEATURE_DIM_V3
)

# v4 & v5 dimensions
GLOBAL_TEMPORAL_DIM: int = 6
GLOBAL_FEATURE_DIM: int = GLOBAL_FEATURE_DIM_V3 + GLOBAL_TEMPORAL_DIM
OPP_ACTIVE_BELIEF_DIM: int = 7
OPP_BENCH_BELIEF_DIM: int = 6
OPP_BENCH_FEATURE_DIM: int = OPP_BENCH_FEATURE_DIM_V3 + OPP_BENCH_BELIEF_DIM

CONTEXT_DIM: int = (
    GLOBAL_FEATURE_DIM
    + (ACTIVE_FEATURE_DIM + MY_ACTIVE_MATCHUP_DIM + ACTIVE_VOLATILE_DIM + OPP_THREAT_DIM)
    + (ACTIVE_FEATURE_DIM + ACTIVE_VOLATILE_DIM + OPP_ACTIVE_BELIEF_DIM)
)
FEATURE_DIM_V4: int = (
    CONTEXT_DIM
    + NUM_MOVE_SLOTS * MOVE_FEAT_DIM_V3
    + NUM_BENCH_SLOTS * BENCH_FEAT_DIM_V3
    + NUM_OPP_BENCH_SLOTS * OPP_BENCH_FEATURE_DIM
    + HISTORY_SLOTS * HISTORY_FEAT_DIM
)

MOVE_FEATURE_DIM: int = 22
BENCH_FEATURE_DIM: int = 12
MOVE_SLOTS: int = NUM_MOVE_SLOTS
MOVE_FEAT_DIM: int = MOVE_FEATURE_DIM
BENCH_SLOTS: int = NUM_BENCH_SLOTS
BENCH_FEAT_DIM: int = BENCH_FEATURE_DIM
OPP_BENCH_SLOTS: int = NUM_OPP_BENCH_SLOTS
OPP_BENCH_FEAT_DIM: int = OPP_BENCH_FEATURE_DIM

PRIV_SLOTS: int = 6
PRIV_FEAT_DIM: int = 10
PRIV_DIM: int = PRIV_SLOTS * PRIV_FEAT_DIM

FEATURE_DIM: int = (
    CONTEXT_DIM
    + MOVE_SLOTS * MOVE_FEAT_DIM
    + BENCH_SLOTS * BENCH_FEAT_DIM
    + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
    + HISTORY_SLOTS * HISTORY_FEAT_DIM
)

assert (
    CONTEXT_DIM
    + MOVE_SLOTS * MOVE_FEAT_DIM
    + BENCH_SLOTS * BENCH_FEAT_DIM
    + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
    + HISTORY_SLOTS * HISTORY_FEAT_DIM
    == FEATURE_DIM
)
assert FEATURE_DIM == 351
assert FEATURE_DIM_V4 == 324
assert FEATURE_DIM_V3 == 233
assert FEATURE_DIM_V2 == 156

_STATUS_INDEX: dict[str, int] = {status: idx for idx, status in enumerate(STATUS_ORDER)}
_CATEGORY_INDEX: dict[str, int] = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}


def _clip01(value: float) -> float:
    v = float(value)
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else v)


def _clip_boost(value: float) -> float:
    v = float(value)
    return -6.0 if v <= -6.0 else (6.0 if v >= 6.0 else v)


def _encode_active(pokemon: ActivePokemonState, out: np.ndarray, offset: int) -> None:
    out[offset] = _clip01(float(pokemon.hp_fraction))
    out[offset + 1] = _clip01(float(pokemon.base_speed) / 255.0)

    if pokemon.status is not None:
        norm_status = pokemon.status.strip().upper()
        if norm_status == "TOX":
            norm_status = "PSN"
        status_idx = _STATUS_INDEX.get(norm_status)
        if status_idx is not None:
            out[offset + 2 + status_idx] = 1.0

    boosts_offset = offset + 2 + len(STATUS_ORDER)
    for idx, stat in enumerate(BOOST_ORDER):
        raw_boost = float(pokemon.boosts.get(stat, 0))
        clipped_boost = _clip_boost(raw_boost)
        out[boosts_offset + idx] = (clipped_boost + 6.0) / 12.0

    base_stats_offset = boosts_offset + len(BOOST_ORDER)
    out[base_stats_offset] = _clip01(float(pokemon.base_hp) / 255.0)
    out[base_stats_offset + 1] = _clip01(float(pokemon.base_atk) / 255.0)
    out[base_stats_offset + 2] = _clip01(float(pokemon.base_def) / 255.0)
    out[base_stats_offset + 3] = _clip01(float(pokemon.base_spa) / 255.0)
    out[base_stats_offset + 4] = _clip01(float(pokemon.base_spd) / 255.0)
    out[offset + 17] = _clip01(float(pokemon.level) / 100.0)


def _encode_active_volatiles(
    pokemon: ActivePokemonState, out: np.ndarray, offset: int
) -> None:
    out[offset] = 1.0 if pokemon.has_substitute else 0.0
    out[offset + 1] = 1.0 if pokemon.is_confused else 0.0
    out[offset + 2] = 1.0 if pokemon.has_leech_seed else 0.0
    out[offset + 3] = 1.0 if pokemon.is_trapped else 0.0
    out[offset + 4] = 1.0 if pokemon.has_reflect else 0.0
    out[offset + 5] = 1.0 if pokemon.has_light_screen else 0.0


def _encode_opp_active_beliefs(
    pokemon: ActivePokemonState, out: np.ndarray, offset: int
) -> None:
    out[offset] = _clip01(float(pokemon.prob_sleep))
    out[offset + 1] = _clip01(float(pokemon.prob_para))
    out[offset + 2] = _clip01(float(pokemon.prob_explosion))
    out[offset + 3] = _clip01(float(pokemon.prob_recovery))
    out[offset + 4] = _clip01(float(pokemon.prob_setup))
    out[offset + 5] = _clip01(float(pokemon.prob_freeze_ice))
    out[offset + 6] = _clip01(float(pokemon.expected_unrevealed_max_dmg))


def _encode_move_base(move: MoveInfo, out: np.ndarray, offset: int) -> None:
    out[offset] = 1.0
    out[offset + 1] = _clip01(float(move.base_power) / 150.0)

    raw_acc = float(move.accuracy)
    acc = raw_acc / 100.0 if raw_acc > 1.0 else raw_acc
    out[offset + 2] = _clip01(acc)

    out[offset + 3] = _clip01(float(move.type_multiplier) / 4.0)
    out[offset + 4] = 1.0 if move.is_stab else 0.0

    cat_idx = _CATEGORY_INDEX.get(move.category.strip().lower())
    if cat_idx is not None:
        out[offset + 5 + cat_idx] = 1.0

    out[offset + 8] = 1.0 if move.inflicts_sleep else 0.0
    out[offset + 9] = 1.0 if move.inflicts_paralyze else 0.0
    out[offset + 10] = 1.0 if move.inflicts_other_status else 0.0
    out[offset + 11] = 1.0 if move.is_heal else 0.0
    out[offset + 12] = 1.0 if move.is_self_boost else 0.0
    out[offset + 13] = 1.0 if move.has_priority else 0.0
    out[offset + 14] = _clip01(float(move.expected_damage))
    out[offset + 15] = 1.0 if move.is_self_ko else 0.0
    out[offset + 16] = 1.0 if move.kills_opponent else 0.0
    out[offset + 17] = _clip01(float(move.accuracy_weighted_damage))


def _encode_move_v3(move: MoveInfo, out: np.ndarray, offset: int) -> None:
    _encode_move_base(move, out, offset)
    out[offset + 18] = _clip01(float(move.pp_fraction))


def _encode_move(move: MoveInfo, out: np.ndarray, offset: int) -> None:
    _encode_move_v3(move, out, offset)
    out[offset + 19] = 1.0 if move.status_move_blocked else 0.0
    out[offset + 20] = _clip01(float(move.heal_net_gain))
    out[offset + 21] = 1.0 if move.is_partial_trap else 0.0


def _encode_bench_base(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    out[offset] = 1.0
    out[offset + 1] = _clip01(float(pokemon.hp_fraction))
    out[offset + 2] = 1.0 if pokemon.can_switch else 0.0
    out[offset + 3] = _clip01(float(pokemon.offensive_multiplier) / 4.0)
    out[offset + 4] = _clip01(float(pokemon.defensive_multiplier) / 4.0)
    out[offset + 5] = _clip01(float(pokemon.bench_outspeeds))
    out[offset + 6] = 1.0 if pokemon.is_incapacitated else 0.0
    out[offset + 7] = 1.0 if pokemon.is_paralyzed else 0.0


def _encode_bench_v3(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    _encode_bench_base(pokemon, out, offset)
    out[offset + 8] = 1.0 if pokemon.is_burned_or_poisoned else 0.0


def _encode_bench(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    _encode_bench_v3(pokemon, out, offset)
    out[offset + 9] = _clip01(float(pokemon.opp_expected_damage_vs_bench))
    out[offset + 10] = _clip01(float(pokemon.bench_max_expected_damage_vs_opp))
    out[offset + 11] = 1.0 if pokemon.bench_is_safe_pivot else 0.0


def _encode_opp_bench_v3(
    pokemon: OpponentBenchPokemonState, out: np.ndarray, offset: int
) -> None:
    out[offset] = 1.0
    out[offset + 1] = _clip01(float(pokemon.hp_fraction))
    out[offset + 2] = 1.0 if pokemon.is_fainted else 0.0
    out[offset + 3] = 1.0 if pokemon.is_incapacitated else 0.0
    out[offset + 4] = 1.0 if pokemon.is_paralyzed else 0.0
    out[offset + 5] = _clip01(float(pokemon.level) / 100.0)
    out[offset + 6] = _clip01(float(pokemon.base_speed) / 255.0)
    out[offset + 7] = _clip01(float(pokemon.base_hp) / 255.0)
    out[offset + 8] = _clip01(float(pokemon.offensive_vs_my_active) / 4.0)
    out[offset + 9] = _clip01(float(pokemon.defensive_vs_my_active) / 4.0)


def _encode_opp_bench(
    pokemon: OpponentBenchPokemonState, out: np.ndarray, offset: int
) -> None:
    _encode_opp_bench_v3(pokemon, out, offset)
    out[offset + 10] = _clip01(float(pokemon.prob_sleep))
    out[offset + 11] = _clip01(float(pokemon.prob_para))
    out[offset + 12] = _clip01(float(pokemon.prob_explosion))
    out[offset + 13] = _clip01(float(pokemon.prob_recovery))
    out[offset + 14] = _clip01(float(pokemon.prob_setup))
    out[offset + 15] = _clip01(float(pokemon.prob_freeze_ice))


def _encode_history_turn(
    turn_state: HistoryTurnState, out: np.ndarray, offset: int
) -> None:
    out[offset] = _clip01(float(turn_state.exists))
    out[offset + 1] = _clip01(float(turn_state.my_was_switch))
    out[offset + 2] = _clip01(float(turn_state.my_used_status))
    out[offset + 3] = _clip01(float(turn_state.my_used_recovery))
    out[offset + 4] = _clip01(float(turn_state.my_dmg_dealt_frac))
    out[offset + 5] = _clip01(float(turn_state.opp_was_switch))
    out[offset + 6] = _clip01(float(turn_state.opp_used_status))
    out[offset + 7] = _clip01(float(turn_state.opp_used_recovery))
    out[offset + 8] = _clip01(float(turn_state.opp_dmg_dealt_frac))
    out[offset + 9] = _clip01(float(turn_state.my_fainted_event))
    out[offset + 10] = _clip01(float(turn_state.opp_fainted_event))
    out[offset + 11] = _clip01(float(turn_state.status_inflicted_event))


def _encode_global_v3(state: BattleState, vec: np.ndarray) -> None:
    my_remaining = (1 if state.my_active.hp_fraction > 0.0 else 0) + sum(
        1 for p in state.my_bench if not p.fainted
    )
    vec[0] = 1.0 if state.force_switch else 0.0
    vec[1] = _clip01(my_remaining / 6.0)
    vec[2] = _clip01(float(state.opponent_remaining_pokemon) / 6.0)
    vec[3] = _clip01(float(state.turn) / 100.0)
    vec[4] = 1.0 if state.opponent_has_sleep else 0.0
    vec[5] = _clip01(float(state.outspeeds))
    vec[6] = 1.0 if state.opponent_has_freeze else 0.0
    vec[7] = _clip01(float(state.opp_unrevealed_count) / 6.0)


def _encode_my_active_v3(state: BattleState, vec: np.ndarray, offset: int) -> int:
    _encode_active(state.my_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    vec[offset] = _clip01(float(state.my_active.offensive_multiplier) / 4.0)
    vec[offset + 1] = _clip01(float(state.my_active.defensive_multiplier) / 4.0)
    offset += MY_ACTIVE_MATCHUP_DIM
    _encode_active_volatiles(state.my_active, vec, offset)
    offset += ACTIVE_VOLATILE_DIM
    vec[offset] = _clip01(float(state.opp_max_expected_damage))
    vec[offset + 1] = 1.0 if state.opp_can_ko_me else 0.0
    vec[offset + 2] = 1.0 if state.opp_has_revealed_recovery else 0.0
    vec[offset + 3] = 1.0 if state.opp_has_revealed_status else 0.0
    offset += OPP_THREAT_DIM
    return offset


def encode_battle_state_v2(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into the legacy 156-dim ``float32`` vector in ``[0.0, 1.0]``."""
    vec = np.zeros(FEATURE_DIM_V2, dtype=np.float32)

    my_remaining = (1 if state.my_active.hp_fraction > 0.0 else 0) + sum(
        1 for p in state.my_bench if not p.fainted
    )
    vec[0] = 1.0 if state.force_switch else 0.0
    vec[1] = _clip01(my_remaining / 6.0)
    vec[2] = _clip01(float(state.opponent_remaining_pokemon) / 6.0)
    vec[3] = _clip01(float(state.turn) / 100.0)
    vec[4] = 1.0 if state.opponent_has_sleep else 0.0
    vec[5] = _clip01(float(state.outspeeds))

    offset = GLOBAL_FEATURE_DIM_V2
    _encode_active(state.my_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    vec[offset] = _clip01(float(state.my_active.offensive_multiplier) / 4.0)
    vec[offset + 1] = _clip01(float(state.my_active.defensive_multiplier) / 4.0)
    offset += MY_ACTIVE_MATCHUP_DIM

    _encode_active(state.opponent_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM

    for slot, move in enumerate(state.my_moves[:NUM_MOVE_SLOTS]):
        _encode_move_base(move, vec, offset + slot * MOVE_FEAT_DIM_V2)
    offset += NUM_MOVE_SLOTS * MOVE_FEAT_DIM_V2

    for slot, bench_mon in enumerate(state.my_bench[:NUM_BENCH_SLOTS]):
        _encode_bench_base(bench_mon, vec, offset + slot * BENCH_FEAT_DIM_V2)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec


def encode_battle_state_v3(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into the legacy v3 233-dim ``float32`` vector in ``[0.0, 1.0]``."""
    vec = np.zeros(FEATURE_DIM_V3, dtype=np.float32)

    _encode_global_v3(state, vec)

    offset = GLOBAL_FEATURE_DIM_V3
    offset = _encode_my_active_v3(state, vec, offset)

    _encode_active(state.opponent_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    _encode_active_volatiles(state.opponent_active, vec, offset)
    offset += ACTIVE_VOLATILE_DIM

    for slot, move in enumerate(state.my_moves[:NUM_MOVE_SLOTS]):
        _encode_move_v3(move, vec, offset + slot * MOVE_FEAT_DIM_V3)
    offset += NUM_MOVE_SLOTS * MOVE_FEAT_DIM_V3

    for slot, bench_mon in enumerate(state.my_bench[:NUM_BENCH_SLOTS]):
        _encode_bench_v3(bench_mon, vec, offset + slot * BENCH_FEAT_DIM_V3)
    offset += NUM_BENCH_SLOTS * BENCH_FEAT_DIM_V3

    for slot, opp_bench_mon in enumerate(state.opponent_bench[:NUM_OPP_BENCH_SLOTS]):
        _encode_opp_bench_v3(opp_bench_mon, vec, offset + slot * OPP_BENCH_FEATURE_DIM_V3)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec


def _encode_v4_or_v5(
    state: BattleState,
    feature_dim: int,
    move_feat_dim: int,
    bench_feat_dim: int,
    encode_move_fn: Callable[[MoveInfo, np.ndarray, int], None],
    encode_bench_fn: Callable[[BenchPokemonState, np.ndarray, int], None],
) -> np.ndarray:
    vec = np.zeros(feature_dim, dtype=np.float32)

    _encode_global_v3(state, vec)
    vec[8] = _clip01(float(state.my_sleep_turns_norm))
    vec[9] = _clip01(float(state.opp_sleep_turns_norm))
    vec[10] = _clip01(float(state.my_toxic_counter_norm))
    vec[11] = _clip01(float(state.opp_toxic_counter_norm))
    vec[12] = 1.0 if state.opp_must_recharge else 0.0
    vec[13] = _clip01(float(state.my_consecutive_switches_norm))

    offset = GLOBAL_FEATURE_DIM
    offset = _encode_my_active_v3(state, vec, offset)

    _encode_active(state.opponent_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    _encode_active_volatiles(state.opponent_active, vec, offset)
    offset += ACTIVE_VOLATILE_DIM
    _encode_opp_active_beliefs(state.opponent_active, vec, offset)
    offset += OPP_ACTIVE_BELIEF_DIM

    for slot, move in enumerate(state.my_moves[:NUM_MOVE_SLOTS]):
        encode_move_fn(move, vec, offset + slot * move_feat_dim)
    offset += NUM_MOVE_SLOTS * move_feat_dim

    for slot, bench_mon in enumerate(state.my_bench[:NUM_BENCH_SLOTS]):
        encode_bench_fn(bench_mon, vec, offset + slot * bench_feat_dim)
    offset += NUM_BENCH_SLOTS * bench_feat_dim

    for slot, opp_bench_mon in enumerate(state.opponent_bench[:NUM_OPP_BENCH_SLOTS]):
        _encode_opp_bench(opp_bench_mon, vec, offset + slot * OPP_BENCH_FEATURE_DIM)
    offset += NUM_OPP_BENCH_SLOTS * OPP_BENCH_FEATURE_DIM

    for slot, hist_turn in enumerate(state.history[:HISTORY_SLOTS]):
        _encode_history_turn(hist_turn, vec, offset + slot * HISTORY_FEAT_DIM)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec


def encode_battle_state_v4(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into the legacy v4 324-dim ``float32`` vector in ``[0.0, 1.0]``."""
    return _encode_v4_or_v5(
        state,
        FEATURE_DIM_V4,
        MOVE_FEAT_DIM_V3,
        BENCH_FEAT_DIM_V3,
        _encode_move_v3,
        _encode_bench_v3,
    )


def encode_battle_state(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into a fixed-size v5 (351-dim) ``float32`` vector in ``[0.0, 1.0]``."""
    return _encode_v4_or_v5(
        state,
        FEATURE_DIM,
        MOVE_FEAT_DIM,
        BENCH_FEAT_DIM,
        _encode_move,
        _encode_bench,
    )


def encode_battle_state_for_dim(state: BattleState, feature_dim: int) -> np.ndarray:
    """Dispatch state encoding to v5 (351), v4 (324), v3 (233), or v2 (156) based on model feature_dim."""
    if feature_dim == FEATURE_DIM:
        return encode_battle_state(state)
    if feature_dim == FEATURE_DIM_V4:
        return encode_battle_state_v4(state)
    if feature_dim == FEATURE_DIM_V3:
        return encode_battle_state_v3(state)
    if feature_dim == FEATURE_DIM_V2:
        return encode_battle_state_v2(state)
    raise ValueError(
        f"Unsupported model feature_dim={feature_dim}. "
        f"Expected {FEATURE_DIM} (v5), {FEATURE_DIM_V4} (v4), "
        f"{FEATURE_DIM_V3} (v3), or {FEATURE_DIM_V2} (v2)."
    )


def _status_upper(pokemon: object) -> str:
    status = getattr(pokemon, "status", None)
    if status is None:
        return ""
    if hasattr(status, "name"):
        return str(status.name).strip().upper()
    return str(status).strip().upper()


def encode_privileged_opponent_team(
    my_battle: AbstractBattle | None,
    opp_battle: AbstractBattle | None,
) -> np.ndarray:
    """Encode the opponent's true 6-Pokemon team (including unrevealed mons) for the asymmetric Critic."""
    vec = np.zeros(PRIV_DIM, dtype=np.float32)
    if opp_battle is None:
        return vec

    raw_team = list((getattr(opp_battle, "team", None) or {}).values())
    if not raw_team:
        return vec

    opp_active = getattr(opp_battle, "active_pokemon", None)

    def _sort_key(mon: object) -> tuple[bool, bool]:
        is_act = (mon is opp_active) or bool(getattr(mon, "active", False))
        is_fnt = bool(getattr(mon, "fainted", False))
        return (not is_act, is_fnt)

    ordered_team = sorted(raw_team, key=_sort_key)[:PRIV_SLOTS]

    my_active = getattr(my_battle, "active_pokemon", None) if my_battle is not None else None
    my_damaging_moves = (
        [
            m
            for m in (getattr(my_active, "moves", None) or {}).values()
            if getattr(m, "base_power", 0) > 0
        ]
        if my_active is not None
        else []
    )
    my_valid_types = (
        [t for t in (getattr(my_active, "types", None) or ()) if t is not None]
        if my_active is not None
        else []
    )

    for slot, mon in enumerate(ordered_team):
        offset = slot * PRIV_FEAT_DIM
        is_act = (mon is opp_active) or bool(getattr(mon, "active", False))
        is_fnt = bool(getattr(mon, "fainted", False))
        status_name = _status_upper(mon)

        raw_level = getattr(mon, "level", None)
        level = int(raw_level) if raw_level and int(raw_level) > 0 else 80
        base_stats = getattr(mon, "base_stats", None) or {}
        base_speed = int(base_stats.get("spe", 80))

        if my_active is not None:
            mon_types = [t for t in (getattr(mon, "types", None) or ()) if t is not None]
            mon_moves = [
                m
                for m in (getattr(mon, "moves", None) or {}).values()
                if getattr(m, "base_power", 0) > 0
            ]
            off_candidates = [float(my_active.damage_multiplier(t)) for t in mon_types]
            off_candidates.extend(float(my_active.damage_multiplier(m)) for m in mon_moves)
            offensive_vs_my_active = max(off_candidates, default=1.0)

            if my_damaging_moves:
                def_candidates = [float(mon.damage_multiplier(m)) for m in my_damaging_moves]
            else:
                def_candidates = [float(mon.damage_multiplier(t)) for t in my_valid_types]
            defensive_vs_my_active = max(def_candidates, default=1.0)
        else:
            offensive_vs_my_active = 1.0
            defensive_vs_my_active = 1.0

        vec[offset] = 1.0
        vec[offset + 1] = _clip01(float(getattr(mon, "current_hp_fraction", 0.0)))
        vec[offset + 2] = 1.0 if is_fnt else 0.0
        vec[offset + 3] = 1.0 if status_name in ("SLP", "FRZ") else 0.0
        vec[offset + 4] = 1.0 if status_name == "PAR" else 0.0
        vec[offset + 5] = 1.0 if is_act else 0.0
        vec[offset + 6] = _clip01(float(level) / 100.0)
        vec[offset + 7] = _clip01(float(base_speed) / 255.0)
        vec[offset + 8] = _clip01(offensive_vs_my_active / 4.0)
        vec[offset + 9] = _clip01(defensive_vs_my_active / 4.0)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec
