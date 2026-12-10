"""Official Gen 1 Random Battles legal Bayesian move-pool inference."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Set as AbstractSet
from functools import lru_cache
from pathlib import Path
from typing import Any

from poke_env.battle import Move, Pokemon

from poke_harness.core.gen1_physics import estimate_move_damage_from_pokemon

_PRIORS_PATH = Path(__file__).with_name("gen1_randbats_priors.json")

SLEEP_MOVES: frozenset[str] = frozenset(
    {"sleeppowder", "hypnosis", "lovelykiss", "sing", "spore"}
)
PRIMARY_PARA_MOVES: frozenset[str] = frozenset({"thunderwave", "stunspore", "glare"})
SECONDARY_PARA_MOVES: frozenset[str] = frozenset({"bodyslam"})
EXPLOSION_MOVES: frozenset[str] = frozenset({"explosion", "selfdestruct"})
RECOVERY_MOVES: frozenset[str] = frozenset({"recover", "softboiled", "rest"})
SETUP_MOVES: frozenset[str] = frozenset(
    {"amnesia", "swordsdance", "agility", "growth", "meditate"}
)
FREEZE_ICE_MOVES: frozenset[str] = frozenset({"blizzard", "icebeam"})

BENCH_BELIEF_KEYS: tuple[str, ...] = (
    "prob_sleep",
    "prob_para",
    "prob_explosion",
    "prob_recovery",
    "prob_setup",
    "prob_freeze_ice",
)
ACTIVE_BELIEF_KEYS: tuple[str, ...] = BENCH_BELIEF_KEYS + ("expected_unrevealed_max_dmg",)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")


def normalize_id(raw: str) -> str:
    """Normalize a Pokémon species or move name to Showdown lowercase alphanumeric ID."""
    return _NON_ALNUM_RE.sub("", raw.strip().lower())


def _load_priors() -> dict[str, frozenset[str]]:
    raw: dict[str, dict[str, Any]] = json.loads(_PRIORS_PATH.read_text(encoding="utf-8"))
    pools: dict[str, frozenset[str]] = {}
    for species, entry in raw.items():
        moves: set[str] = set()
        for key in ("moves", "essentialMoves", "exclusiveMoves", "comboMoves"):
            for move_id in entry.get(key, ()):
                norm_move = normalize_id(str(move_id))
                if norm_move:
                    moves.add(norm_move)
        pools[normalize_id(species)] = frozenset(moves)
    return pools


_SPECIES_MOVE_POOLS: dict[str, frozenset[str]] = _load_priors()
_MOVE_CACHE: dict[str, Move] = {}


def _get_gen1_move(move_id: str) -> Move | None:
    move = _MOVE_CACHE.get(move_id)
    if move is None:
        try:
            move = Move(move_id, gen=1)
        except Exception:
            return None
        _MOVE_CACHE[move_id] = move
    return move


def get_species_move_pool(species: str) -> frozenset[str]:
    """Return the deduplicated official Gen 1 Random Battles move pool for ``species``."""
    return _SPECIES_MOVE_POOLS.get(normalize_id(species), frozenset())


def get_randbats_move_tooltip(
    species: str,
    revealed_moves: Iterable[str],
) -> dict[str, Any]:
    """Build the public `/randbats` move-pool tooltip for an opponent Pokémon."""
    revealed_clean = sorted({norm for m in revealed_moves if m and (norm := normalize_id(str(m)))})
    slots_remaining = max(0, 4 - len(revealed_clean))
    full_pool = get_species_move_pool(species)
    if slots_remaining == 0 or not full_pool:
        possible_unrevealed_moves: list[str] = []
    else:
        possible_unrevealed_moves = sorted(full_pool - set(revealed_clean))
    return {
        "revealed_moves": revealed_clean,
        "possible_unrevealed_moves": possible_unrevealed_moves,
        "slots_remaining": slots_remaining,
    }


def hypergeometric_at_least_one(
    pool_size: int,
    category_size: int,
    remaining_slots: int,
) -> float:
    """Compute ``P(X >= 1)`` when sampling ``remaining_slots`` without replacement.

    Draws from ``pool_size`` unrevealed moves containing ``category_size`` target moves.
    """
    M = int(pool_size)
    k = int(category_size)
    r = int(remaining_slots)
    if k <= 0 or r <= 0 or M <= 0:
        return 0.0
    if k >= M - r + 1:
        return 1.0
    p_none = 1.0
    for i in range(r):
        p_none *= 1.0 - (k / (M - i))
    return float(min(1.0, max(0.0, 1.0 - p_none)))


def _prob_any(
    revealed_norm: AbstractSet[str],
    unrevealed_pool: AbstractSet[str],
    remaining_slots: int,
    category: AbstractSet[str],
) -> float:
    if revealed_norm & category:
        return 1.0
    return hypergeometric_at_least_one(
        len(unrevealed_pool),
        len(unrevealed_pool & category),
        remaining_slots,
    )


@lru_cache(maxsize=4096)
def _compute_bench_threat_beliefs_cached(
    species_norm: str,
    revealed_frozen: frozenset[str],
) -> tuple[float, ...]:
    """Memoized 6-tuple of legal move-threat probabilities for normalized inputs."""
    full_pool = _SPECIES_MOVE_POOLS.get(species_norm, frozenset())
    if not full_pool:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    remaining_slots = max(0, 4 - len(revealed_frozen))
    unrevealed_pool = full_pool - revealed_frozen

    p_sleep = _prob_any(revealed_frozen, unrevealed_pool, remaining_slots, SLEEP_MOVES)
    p_primary_para = _prob_any(
        revealed_frozen, unrevealed_pool, remaining_slots, PRIMARY_PARA_MOVES
    )
    p_bodyslam = _prob_any(
        revealed_frozen, unrevealed_pool, remaining_slots, SECONDARY_PARA_MOVES
    )
    p_para = min(1.0, max(0.0, 1.0 - (1.0 - p_primary_para) * (1.0 - 0.30 * p_bodyslam)))
    p_explosion = _prob_any(
        revealed_frozen, unrevealed_pool, remaining_slots, EXPLOSION_MOVES
    )
    p_recovery = _prob_any(
        revealed_frozen, unrevealed_pool, remaining_slots, RECOVERY_MOVES
    )
    p_setup = _prob_any(revealed_frozen, unrevealed_pool, remaining_slots, SETUP_MOVES)
    p_freeze_ice = _prob_any(
        revealed_frozen, unrevealed_pool, remaining_slots, FREEZE_ICE_MOVES
    )
    return (p_sleep, p_para, p_explosion, p_recovery, p_setup, p_freeze_ice)


def compute_bench_threat_beliefs(
    species: str,
    revealed_moves: AbstractSet[str],
) -> dict[str, float]:
    """Compute the 6 legal move-threat probabilities for an opponent Pokémon."""
    species_norm = normalize_id(species)
    revealed_frozen = frozenset(normalize_id(m) for m in revealed_moves if m)
    probs = _compute_bench_threat_beliefs_cached(species_norm, revealed_frozen)
    return dict(zip(BENCH_BELIEF_KEYS, probs))


def compute_belief_features(
    species: str,
    revealed_moves: AbstractSet[str],
    opp_pokemon: Pokemon | None = None,
    my_active: Pokemon | None = None,
    *,
    my_has_reflect: bool | None = None,
    my_has_light_screen: bool | None = None,
) -> dict[str, float]:
    """Compute the 7 Bayesian belief features for an active opponent Pokémon."""
    full_pool = get_species_move_pool(species)
    if not full_pool:
        return {key: 0.0 for key in ACTIVE_BELIEF_KEYS}

    revealed_norm = {normalize_id(m) for m in revealed_moves if m}
    remaining_slots = max(0, 4 - len(revealed_norm))
    unrevealed_pool = full_pool - revealed_norm

    beliefs = compute_bench_threat_beliefs(species, revealed_norm)

    expected_unrevealed_max_dmg = 0.0
    M = len(unrevealed_pool)
    if opp_pokemon is not None and my_active is not None and remaining_slots > 0 and M > 0:
        p_m = hypergeometric_at_least_one(M, 1, remaining_slots)
        best = 0.0
        for move_id in unrevealed_pool:
            move = _get_gen1_move(move_id)
            if move is None:
                continue
            dmg_m = estimate_move_damage_from_pokemon(
                move,
                opp_pokemon,
                my_active,
                defender_has_reflect=my_has_reflect,
                defender_has_light_screen=my_has_light_screen,
            )
            score = p_m * dmg_m
            if score > best:
                best = score
        expected_unrevealed_max_dmg = float(min(1.0, max(0.0, best)))

    beliefs["expected_unrevealed_max_dmg"] = expected_unrevealed_max_dmg
    return beliefs
