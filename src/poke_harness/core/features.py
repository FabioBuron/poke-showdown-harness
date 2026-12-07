"""Fixed-size float32 feature encoder for ``BattleState``.

Feature vector layout (``FEATURE_DIM = 156``):
- ``[0:6]``    Global features (``GLOBAL_FEATURE_DIM = 6``):
  - ``0``: ``force_switch`` (1.0 or 0.0)
  - ``1``: ``my_remaining / 6.0``
  - ``2``: ``opponent_remaining_pokemon / 6.0``
  - ``3``: ``min(turn / 100.0, 1.0)``
  - ``4``: ``opponent_has_sleep`` (1.0 or 0.0)
  - ``5``: ``outspeeds`` (0.0, 0.5, or 1.0)
- ``[6:26]``   My active Pokémon (``ACTIVE_FEATURE_DIM + MY_ACTIVE_MATCHUP_DIM = 18 + 2 = 20``):
  - ``0``: ``hp_fraction``
  - ``1``: ``base_speed / 255.0``
  - ``2:7``: status one-hot (``PAR``, ``SLP``, ``FRZ``, ``BRN``, ``PSN``; ``TOX`` -> ``PSN``)
  - ``7:12``: normalized stat boosts (``atk``, ``def``, ``spa``, ``spd``, ``spe``) in ``[0.0, 1.0]``
  - ``12:17``: base stats (``base_hp``, ``base_atk``, ``base_def``, ``base_spa``, ``base_spd``) / 255.0
  - ``17``: ``level / 100.0``
  - ``18:20``: ``offensive_multiplier / 4.0``, ``defensive_multiplier / 4.0``
- ``[26:44]``  Opponent active Pokémon (``ACTIVE_FEATURE_DIM = 18``), first 18 features.
- ``[44:116]`` My moves (``NUM_MOVE_SLOTS * MOVE_FEATURE_DIM = 4 * 18 = 72``):
  Each 18-feature slot:
  - ``0``: ``exists`` (1.0 or 0.0)
  - ``1``: ``base_power / 150.0``
  - ``2``: ``accuracy`` (divided by 100.0 if > 1.0)
  - ``3``: ``type_multiplier / 4.0``
  - ``4``: ``is_stab`` (1.0 or 0.0)
  - ``5:8``: category one-hot (``physical``, ``special``, ``status``)
  - ``8``: ``inflicts_sleep`` (1.0 or 0.0)
  - ``9``: ``inflicts_paralyze`` (1.0 or 0.0)
  - ``10``: ``inflicts_other_status`` (1.0 or 0.0)
  - ``11``: ``is_heal`` (1.0 or 0.0)
  - ``12``: ``is_self_boost`` (1.0 or 0.0)
  - ``13``: ``has_priority`` (1.0 or 0.0)
  - ``14``: ``expected_damage`` in ``[0.0, 1.0]``
  - ``15``: ``is_self_ko`` (1.0 or 0.0)
  - ``16``: ``kills_opponent`` (1.0 or 0.0)
  - ``17``: ``accuracy_weighted_damage`` in ``[0.0, 1.0]``
- ``[116:156]`` My bench (``NUM_BENCH_SLOTS * BENCH_FEATURE_DIM = 5 * 8 = 40``):
  Each 8-feature slot:
  - ``0``: ``exists`` (1.0 or 0.0)
  - ``1``: ``hp_fraction``
  - ``2``: ``can_switch`` (1.0 or 0.0)
  - ``3``: ``offensive_multiplier / 4.0``
  - ``4``: ``defensive_multiplier / 4.0``
  - ``5``: ``bench_outspeeds`` (0.0, 0.5, or 1.0)
  - ``6``: ``is_incapacitated`` (1.0 or 0.0)
  - ``7``: ``is_paralyzed`` (1.0 or 0.0)
"""

from __future__ import annotations

import numpy as np

from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    MoveInfo,
)

STATUS_ORDER: tuple[str, ...] = ("PAR", "SLP", "FRZ", "BRN", "PSN")
BOOST_ORDER: tuple[str, ...] = ("atk", "def", "spa", "spd", "spe")
CATEGORY_ORDER: tuple[str, ...] = ("physical", "special", "status")

NUM_MOVE_SLOTS: int = 4
NUM_BENCH_SLOTS: int = 5

GLOBAL_FEATURE_DIM: int = 6
ACTIVE_FEATURE_DIM: int = 18
MY_ACTIVE_MATCHUP_DIM: int = 2
MOVE_FEATURE_DIM: int = 18
BENCH_FEATURE_DIM: int = 8

FEATURE_DIM: int = (
    GLOBAL_FEATURE_DIM
    + ACTIVE_FEATURE_DIM
    + MY_ACTIVE_MATCHUP_DIM
    + ACTIVE_FEATURE_DIM
    + NUM_MOVE_SLOTS * MOVE_FEATURE_DIM
    + NUM_BENCH_SLOTS * BENCH_FEATURE_DIM
)

CONTEXT_DIM: int = (
    GLOBAL_FEATURE_DIM
    + ACTIVE_FEATURE_DIM
    + MY_ACTIVE_MATCHUP_DIM
    + ACTIVE_FEATURE_DIM
)
MOVE_SLOTS: int = NUM_MOVE_SLOTS
MOVE_FEAT_DIM: int = MOVE_FEATURE_DIM
BENCH_SLOTS: int = NUM_BENCH_SLOTS
BENCH_FEAT_DIM: int = BENCH_FEATURE_DIM

assert CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM + BENCH_SLOTS * BENCH_FEAT_DIM == FEATURE_DIM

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


def _encode_move(move: MoveInfo, out: np.ndarray, offset: int) -> None:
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


def _encode_bench(pokemon: BenchPokemonState, out: np.ndarray, offset: int) -> None:
    out[offset] = 1.0
    out[offset + 1] = _clip01(float(pokemon.hp_fraction))
    out[offset + 2] = 1.0 if pokemon.can_switch else 0.0
    out[offset + 3] = _clip01(float(pokemon.offensive_multiplier) / 4.0)
    out[offset + 4] = _clip01(float(pokemon.defensive_multiplier) / 4.0)
    out[offset + 5] = _clip01(float(pokemon.bench_outspeeds))
    out[offset + 6] = 1.0 if pokemon.is_incapacitated else 0.0
    out[offset + 7] = 1.0 if pokemon.is_paralyzed else 0.0


def encode_battle_state(state: BattleState) -> np.ndarray:
    """Encode a ``BattleState`` into a fixed-size ``float32`` vector in ``[0.0, 1.0]``.

    Args:
        state: Extracted battle state snapshot.

    Returns:
        1D ``np.ndarray`` of shape ``(FEATURE_DIM,)`` and dtype ``np.float32``
        with all values guaranteed finite and within ``[0.0, 1.0]``.
    """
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

    offset = GLOBAL_FEATURE_DIM
    _encode_active(state.my_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM
    vec[offset] = _clip01(float(state.my_active.offensive_multiplier) / 4.0)
    vec[offset + 1] = _clip01(float(state.my_active.defensive_multiplier) / 4.0)
    offset += MY_ACTIVE_MATCHUP_DIM

    _encode_active(state.opponent_active, vec, offset)
    offset += ACTIVE_FEATURE_DIM

    for slot, move in enumerate(state.my_moves[:NUM_MOVE_SLOTS]):
        _encode_move(move, vec, offset + slot * MOVE_FEATURE_DIM)
    offset += NUM_MOVE_SLOTS * MOVE_FEATURE_DIM

    for slot, bench_mon in enumerate(state.my_bench[:NUM_BENCH_SLOTS]):
        _encode_bench(bench_mon, vec, offset + slot * BENCH_FEATURE_DIM)

    np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(vec, 0.0, 1.0, out=vec)
    return vec
