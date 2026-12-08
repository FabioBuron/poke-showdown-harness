"""Fixed-size float32 feature encoder for ``BattleState``.

Feature vector layout v3 (``FEATURE_DIM = 233``):
- ``[0:8]``     Global features (``GLOBAL_FEATURE_DIM = 8``):
  - ``0``: ``force_switch`` (1.0 or 0.0)
  - ``1``: ``my_remaining / 6.0``
  - ``2``: ``opponent_remaining_pokemon / 6.0``
  - ``3``: ``min(turn / 100.0, 1.0)``
  - ``4``: ``opponent_has_sleep`` (1.0 or 0.0)
  - ``5``: ``outspeeds`` (0.0, 0.5, or 1.0)
  - ``6``: ``opponent_has_freeze`` (1.0 or 0.0)
  - ``7``: ``opp_unrevealed_count / 6.0``
- ``[8:38]``    My active Pokémon (``18 + 2 + 6 + 4 = 30``):
  - ``0..17``: base active features
  - ``18:20``: ``offensive_multiplier / 4.0``, ``defensive_multiplier / 4.0``
  - ``20:26``: volatiles/screens (``has_substitute``, ``is_confused``, ``has_leech_seed``, ``is_trapped``, ``has_reflect``, ``has_light_screen``)
  - ``26:30``: opponent threat (``opp_max_expected_damage``, ``opp_can_ko_me``, ``opp_has_revealed_recovery``, ``opp_has_revealed_status``)
- ``[38:62]``   Opponent active Pokémon (``18 + 6 = 24``):
  - ``0..17``: base active features
  - ``18:24``: volatiles/screens
- ``[62:138]``  My moves (``NUM_MOVE_SLOTS * MOVE_FEATURE_DIM = 4 * 19 = 76``):
  - ``0..17``: v2 move features
  - ``18``: ``pp_fraction`` in ``[0.0, 1.0]``
- ``[138:183]`` My bench (``NUM_BENCH_SLOTS * BENCH_FEATURE_DIM = 5 * 9 = 45``):
  - ``0..7``: v2 bench features
  - ``8``: ``is_burned_or_poisoned`` (1.0 or 0.0)
- ``[183:233]`` Opponent bench (``NUM_OPP_BENCH_SLOTS * OPP_BENCH_FEATURE_DIM = 5 * 10 = 50``):
  - ``0``: ``exists`` (1.0 or 0.0)
  - ``1``: ``hp_fraction``
  - ``2``: ``is_fainted`` (1.0 or 0.0)
  - ``3``: ``is_incapacitated`` (1.0 or 0.0)
  - ``4``: ``is_paralyzed`` (1.0 or 0.0)
  - ``5``: ``level / 100.0``
  - ``6``: ``base_speed / 255.0``
  - ``7``: ``base_hp / 255.0``
  - ``8``: ``offensive_vs_my_active / 4.0``
  - ``9``: ``defensive_vs_my_active / 4.0``

Legacy v2 layout (``FEATURE_DIM_V2 = 156``) is preserved via ``encode_battle_state_v2``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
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

# v3 dimensions
GLOBAL_FEATURE_DIM: int = 8
ACTIVE_VOLATILE_DIM: int = 6
OPP_THREAT_DIM: int = 4
MOVE_FEATURE_DIM: int = 19
BENCH_FEATURE_DIM: int = 9
OPP_BENCH_FEATURE_DIM: int = 10

CONTEXT_DIM: int = (
    GLOBAL_FEATURE_DIM
    + (ACTIVE_FEATURE_DIM + MY_ACTIVE_MATCHUP_DIM + ACTIVE_VOLATILE_DIM + OPP_THREAT_DIM)
    + (ACTIVE_FEATURE_DIM + ACTIVE_VOLATILE_DIM)
)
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
)

assert (
    CONTEXT_DIM
    + MOVE_SLOTS * MOVE_FEAT_DIM
    + BENCH_SLOTS * BENCH_FEAT_DIM
    + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
    == FEATURE_DIM
)
assert FEATURE_DIM == 233
assert FEATURE_DIM_V2 == 156

_STATUS_INDEX: dict[str, int] = {status: idx for idx, status in enumerate(STATUS_ORDER)}
_CATEGORY_INDEX: dict[str, int] = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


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
        clipped_boost = float(np.clip(raw_boost, -6.0, 6.0))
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


def _encode_move(move: MoveInfo, out: np.ndarray, offset: int) -> None:
    _encode_move_base(move, out, offset)
    out[offset + 18] = _clip01(float(move.pp_fraction))


def _encode_bench_base(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    out[offset] = 1.0
    out[offset + 1] = _clip01(float(pokemon.hp_fraction))
    out[offset + 2] = 1.0 if pokemon.can_switch else 0.0
    out[offset + 3] = _clip01(float(pokemon.offensive_multiplier) / 4.0)
    out[offset + 4] = _clip01(float(pokemon.defensive_multiplier) / 4.0)
    out[offset + 5] = _clip01(float(pokemon.bench_outspeeds))
    out[offset + 6] = 1.0 if pokemon.is_incapacitated else 0.0
    out[offset + 7] = 1.0 if pokemon.is_paralyzed else 0.0


def _encode_bench(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    _encode_bench_base(pokemon, out, offset)
    out[offset + 8] = 1.0 if pokemon.is_burned_or_poisoned else 0.0


def _encode_opp_bench(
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


def encode_battle_state(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into a fixed-size v3 ``float32`` vector in ``[0.0, 1.0]``."""
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)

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

    offset = GLOBAL_FEATURE_DIM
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

    _encode_active(state.opponent_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    _encode_active_volatiles(state.opponent_active, vec, offset)
    offset += ACTIVE_VOLATILE_DIM

    for slot, move in enumerate(state.my_moves[:NUM_MOVE_SLOTS]):
        _encode_move(move, vec, offset + slot * MOVE_FEATURE_DIM)
    offset += NUM_MOVE_SLOTS * MOVE_FEATURE_DIM

    for slot, bench_mon in enumerate(state.my_bench[:NUM_BENCH_SLOTS]):
        _encode_bench(bench_mon, vec, offset + slot * BENCH_FEATURE_DIM)
    offset += NUM_BENCH_SLOTS * BENCH_FEATURE_DIM

    for slot, opp_bench_mon in enumerate(state.opponent_bench[:NUM_OPP_BENCH_SLOTS]):
        _encode_opp_bench(opp_bench_mon, vec, offset + slot * OPP_BENCH_FEATURE_DIM)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec


def encode_battle_state_for_dim(state: BattleState, feature_dim: int) -> np.ndarray:
    """Dispatch state encoding to v3 (233) or legacy v2 (156) based on model feature_dim."""
    if feature_dim == FEATURE_DIM:
        return encode_battle_state(state)
    if feature_dim == FEATURE_DIM_V2:
        return encode_battle_state_v2(state)
    raise ValueError(
        f"Unsupported model feature_dim={feature_dim}. "
        f"Expected {FEATURE_DIM} (v3) or {FEATURE_DIM_V2} (v2)."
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
