"""Pure Gen 1 stat and damage estimation helpers shared across state and priors."""

from __future__ import annotations

from typing import Mapping

from poke_env.battle import Effect, Move, MoveCategory, Pokemon, PokemonType

HIGH_CRIT_MOVES = frozenset({"slash", "razorleaf", "crabhammer", "karatechop"})
GEN1_SPECIAL_TYPES = frozenset(
    {
        PokemonType.FIRE,
        PokemonType.WATER,
        PokemonType.GRASS,
        PokemonType.ELECTRIC,
        PokemonType.PSYCHIC,
        PokemonType.ICE,
        PokemonType.DRAGON,
    }
)
_LIGHT_SCREEN_EFFECT = getattr(Effect, "LIGHT_SCREEN", None)


def est_max_hp(base_hp: int, level: int) -> float:
    """Estimate Gen 1 max HP assuming max DVs (15) and standard Random Battle Stat Exp."""
    return float(int(((base_hp + 15) * 2 + 63) * level / 100) + level + 10)


def est_stat(base_stat: int, level: int) -> float:
    """Estimate Gen 1 non-HP stat assuming max DVs (15) and standard Random Battle Stat Exp."""
    return float(int(((base_stat + 15) * 2 + 63) * level / 100) + 5)


def extract_level(pokemon: Pokemon) -> int:
    """Extract Pokémon level with a Random Battle default fallback of 80."""
    raw = getattr(pokemon, "level", None)
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return 80


def boost_multiplier(stage: int) -> float:
    """Convert a Gen 1 stat stage in [-6, 6] into a multiplicative modifier."""
    stage = max(-6, min(6, int(stage)))
    return (2.0 + stage) / 2.0 if stage >= 0 else 2.0 / (2.0 - stage)


def estimate_move_damage_core(
    move: Move,
    attacker_poke: Pokemon,
    defender_poke: Pokemon,
    *,
    attacker_level: int,
    attacker_base_atk: int,
    attacker_base_spa: int,
    attacker_boosts: Mapping[str, int],
    attacker_status: str | None,
    defender_level: int,
    defender_base_hp: int,
    defender_base_def: int,
    defender_base_spd: int,
    defender_boosts: Mapping[str, int],
    defender_hp_fraction: float,
    defender_has_reflect: bool,
    defender_has_light_screen: bool,
    attacker_base_speed: int | None = None,
) -> float:
    """Estimate Gen 1 move damage as a clipped fraction in [0.0, 1.0] of defender max HP."""
    move_id = move.id.lower()
    category_name = (
        move.category.name.lower()
        if isinstance(move.category, MoveCategory)
        else str(move.category).lower()
    )
    type_multiplier = (
        float(defender_poke.damage_multiplier(move))
        if move.type is not None
        else 1.0
    )
    def_max_hp = max(est_max_hp(defender_base_hp, defender_level), 1.0)

    if category_name == "status" or type_multiplier == 0.0:
        return 0.0
    if move_id in ("seismictoss", "nightshade"):
        expected_damage = float(attacker_level) / def_max_hp
    elif move_id == "sonicboom":
        expected_damage = 20.0 / def_max_hp
    elif move_id == "dragonrage":
        expected_damage = 40.0 / def_max_hp
    elif move_id == "superfang":
        expected_damage = 0.5 * max(0.0, float(defender_hp_fraction))
    elif move.base_power > 0:
        if attacker_base_speed is None:
            atk_stats = getattr(attacker_poke, "base_stats", None) or {}
            resolved_base_speed = int(atk_stats.get("spe", 80))
        else:
            resolved_base_speed = int(attacker_base_speed)
        base_t = max(1, resolved_base_speed // 2)
        is_high_crit = move_id in HIGH_CRIT_MOVES
        crit_prob = (
            min(255, base_t * 8) / 256.0
            if is_high_crit
            else min(255, base_t) / 256.0
        )

        is_self_ko = move_id in {"explosion", "selfdestruct"} or bool(
            getattr(move, "self_destruct", None)
        )
        is_stab = bool(
            move.type is not None
            and move.type in [t for t in attacker_poke.types if t is not None]
        )
        if category_name == "physical":
            unboosted_atk = est_stat(attacker_base_atk, attacker_level)
            atk_eff = unboosted_atk * boost_multiplier(attacker_boosts.get("atk", 0))
            if (attacker_status or "").strip().upper() == "BRN":
                atk_eff *= 0.5
            unboosted_def = est_stat(defender_base_def, defender_level)
            def_eff = unboosted_def * boost_multiplier(defender_boosts.get("def", 0))
            if defender_has_reflect:
                def_eff *= 2.0
            if is_self_ko:
                def_eff = max(def_eff * 0.5, 1.0)
                unboosted_def = max(unboosted_def * 0.5, 1.0)
        else:
            unboosted_atk = est_stat(attacker_base_spa, attacker_level)
            atk_eff = unboosted_atk * boost_multiplier(attacker_boosts.get("spa", 0))
            unboosted_def = est_stat(defender_base_spd, defender_level)
            def_eff = unboosted_def * boost_multiplier(defender_boosts.get("spd", 0))
            if defender_has_light_screen:
                def_eff *= 2.0

        lvl = float(attacker_level)
        bp = float(move.base_power)
        stab = 1.5 if is_stab else 1.0
        normal_raw = (
            (((2.0 * lvl / 5.0 + 2.0) * bp * (atk_eff / max(def_eff, 1.0))) / 50.0 + 2.0)
            * stab
            * type_multiplier
        )
        crit_raw = (
            (
                ((2.0 * (2.0 * lvl) / 5.0 + 2.0) * bp * (unboosted_atk / max(unboosted_def, 1.0)))
                / 50.0
                + 2.0
            )
            * stab
            * type_multiplier
        )
        normal_dmg = normal_raw / def_max_hp
        crit_dmg = crit_raw / def_max_hp
        expected_damage = (1.0 - crit_prob) * normal_dmg + crit_prob * crit_dmg
    else:
        expected_damage = 0.0

    return min(1.0, max(0.0, float(expected_damage)))


def estimate_move_damage_from_pokemon(
    move: Move,
    attacker_poke: Pokemon,
    defender_poke: Pokemon,
    *,
    defender_has_reflect: bool | None = None,
    defender_has_light_screen: bool | None = None,
) -> float:
    """Estimate Gen 1 move damage directly from two poke-env ``Pokemon`` objects."""
    atk_stats = getattr(attacker_poke, "base_stats", None) or {}
    def_stats = getattr(defender_poke, "base_stats", None) or {}
    atk_status = (
        attacker_poke.status.name.lower()
        if getattr(attacker_poke, "status", None) is not None
        else None
    )
    def_effects = getattr(defender_poke, "effects", None) or {}
    has_reflect = (
        (Effect.REFLECT in def_effects)
        if defender_has_reflect is None
        else bool(defender_has_reflect)
    )
    has_light_screen = (
        (_LIGHT_SCREEN_EFFECT is not None and _LIGHT_SCREEN_EFFECT in def_effects)
        if defender_has_light_screen is None
        else bool(defender_has_light_screen)
    )
    return estimate_move_damage_core(
        move,
        attacker_poke,
        defender_poke,
        attacker_level=extract_level(attacker_poke),
        attacker_base_atk=int(atk_stats.get("atk", 80)),
        attacker_base_spa=int(atk_stats.get("spa", 80)),
        attacker_boosts=getattr(attacker_poke, "boosts", None) or {},
        attacker_status=atk_status,
        defender_level=extract_level(defender_poke),
        defender_base_hp=int(def_stats.get("hp", 80)),
        defender_base_def=int(def_stats.get("def", 80)),
        defender_base_spd=int(def_stats.get("spd", 80)),
        defender_boosts=getattr(defender_poke, "boosts", None) or {},
        defender_hp_fraction=float(getattr(defender_poke, "current_hp_fraction", 1.0)),
        defender_has_reflect=has_reflect,
        defender_has_light_screen=has_light_screen,
        attacker_base_speed=int(atk_stats.get("spe", 80)),
    )
