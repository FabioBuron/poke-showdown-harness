from __future__ import annotations

from typing import Literal, cast

from poke_env.battle import (
    AbstractBattle,
    Effect,
    Move,
    MoveCategory,
    Pokemon,
    PokemonType,
    SideCondition,
    Status,
    Target,
)
from pydantic import BaseModel, Field


MoveCategoryLiteral = Literal["physical", "special", "status"]

_TRAPPING_EFFECTS = frozenset(
    {
        Effect.PARTIALLY_TRAPPED,
        Effect.TRAPPED,
        Effect.WRAP,
        Effect.BIND,
        Effect.CLAMP,
        Effect.FIRE_SPIN,
    }
)
_LIGHT_SCREEN_EFFECT = getattr(Effect, "LIGHT_SCREEN", None)
_HIGH_CRIT_MOVES = frozenset({"slash", "razorleaf", "crabhammer", "karatechop"})
_GEN1_SPECIAL_TYPES = frozenset(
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


class MoveInfo(BaseModel):
    id: str
    type: str
    category: MoveCategoryLiteral
    base_power: int
    accuracy: float
    type_multiplier: float
    is_stab: bool
    inflicts_sleep: bool = False
    inflicts_paralyze: bool = False
    inflicts_other_status: bool = False
    is_heal: bool = False
    is_self_boost: bool = False
    has_priority: bool = False
    expected_damage: float = 0.0
    is_self_ko: bool = False
    kills_opponent: bool = False
    accuracy_weighted_damage: float = 0.0
    pp_fraction: float = 1.0


class ActivePokemonState(BaseModel):
    species: str
    hp_fraction: float
    types: list[str]
    status: str | None
    boosts: dict[str, int]
    base_speed: int
    base_hp: int = 80
    base_atk: int = 80
    base_def: int = 80
    base_spa: int = 80
    base_spd: int = 80
    level: int = 80
    offensive_multiplier: float = 1.0
    defensive_multiplier: float = 1.0
    has_substitute: bool = False
    is_confused: bool = False
    has_leech_seed: bool = False
    is_trapped: bool = False
    has_reflect: bool = False
    has_light_screen: bool = False


class BenchPokemonState(BaseModel):
    species: str
    hp_fraction: float
    types: list[str]
    status: str | None
    fainted: bool
    offensive_multiplier: float
    defensive_multiplier: float
    can_switch: bool
    bench_outspeeds: float = 0.5
    is_incapacitated: bool = False
    is_paralyzed: bool = False
    is_burned_or_poisoned: bool = False


class OpponentBenchPokemonState(BaseModel):
    species: str
    hp_fraction: float
    is_fainted: bool
    is_incapacitated: bool = False
    is_paralyzed: bool = False
    level: int = 80
    base_speed: int = 80
    base_hp: int = 80
    offensive_vs_my_active: float = 1.0
    defensive_vs_my_active: float = 1.0


class BattleState(BaseModel):
    turn: int
    my_active: ActivePokemonState
    my_moves: list[MoveInfo]
    my_bench: list[BenchPokemonState]
    opponent_active: ActivePokemonState
    opponent_remaining_pokemon: int
    force_switch: bool
    opponent_has_sleep: bool = False
    outspeeds: float = 0.5
    opponent_has_freeze: bool = False
    opp_unrevealed_count: int = 0
    opp_max_expected_damage: float = 0.0
    opp_can_ko_me: bool = False
    opp_has_revealed_recovery: bool = False
    opp_has_revealed_status: bool = False
    opponent_bench: list[OpponentBenchPokemonState] = Field(default_factory=list)


def compute_bench_multipliers(
    bench_pokemon: Pokemon,
    opponent_active: Pokemon,
) -> tuple[float, float]:
    """Calcula los multiplicadores de tipo ofensivo y defensivo de un Pokémon de banca frente al activo rival.

    Args:
        bench_pokemon: Pokémon en la banca del jugador.
        opponent_active: Pokémon activo actual del oponente.

    Returns:
        Tupla `(offensive_multiplier, defensive_multiplier)` donde:
        - `offensive_multiplier`: máximo multiplicador de daño de los movimientos de daño directo
          (`move.base_power > 0`) de `bench_pokemon` contra `opponent_active`, o `0.0` si no tiene
          movimientos de daño directo.
        - `defensive_multiplier`: máximo multiplicador de daño que recibiría `bench_pokemon`
          frente a los tipos válidos de `opponent_active` (peor caso de STAB al entrar), o `1.0`
          si `opponent_active` no tiene tipos válidos.
    """
    offensive_multiplier = max(
        (
            float(opponent_active.damage_multiplier(move))
            for move in bench_pokemon.moves.values()
            if move.base_power > 0
        ),
        default=0.0,
    )
    defensive_multiplier = max(
        (
            float(bench_pokemon.damage_multiplier(poke_type))
            for poke_type in opponent_active.types
            if poke_type is not None
        ),
        default=1.0,
    )
    return offensive_multiplier, defensive_multiplier


def _normalize_types(pokemon: Pokemon) -> list[str]:
    return [t.name.lower() for t in pokemon.types if t is not None]


def _normalize_status(pokemon: Pokemon) -> str | None:
    return pokemon.status.name.lower() if pokemon.status is not None else None


def _is_self_target(move: Move) -> bool:
    target = getattr(move, "target", None)
    return target == Target.SELF or (isinstance(target, str) and target.lower() == "self")


def _move_priority(move: Move) -> int:
    try:
        return int(move.priority or 0)
    except KeyError:
        return int((getattr(move, "entry", None) or {}).get("priority", 0))


def est_max_hp(base_hp: int, level: int) -> float:
    """Estimate Gen 1 max HP assuming max DVs (15) and standard Random Battle Stat Exp."""
    return float(int(((base_hp + 15) * 2 + 63) * level / 100) + level + 10)


def est_stat(base_stat: int, level: int) -> float:
    """Estimate Gen 1 non-HP stat assuming max DVs (15) and standard Random Battle Stat Exp."""
    return float(int(((base_stat + 15) * 2 + 63) * level / 100) + 5)


def _extract_level(pokemon: Pokemon) -> int:
    raw = getattr(pokemon, "level", None)
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return 80


def _boost_multiplier(stage: int) -> float:
    stage = max(-6, min(6, int(stage)))
    return (2.0 + stage) / 2.0 if stage >= 0 else 2.0 / (2.0 - stage)


def _effective_speed(active: ActivePokemonState) -> float:
    spe_boost = _boost_multiplier(active.boosts.get("spe", 0))
    status = (active.status or "").strip().upper()
    par_mult = 0.25 if status == "PAR" else 1.0
    return est_stat(active.base_speed, active.level) * spe_boost * par_mult


def _extract_active_pokemon(
    pokemon: Pokemon,
    *,
    side_conditions: dict | None = None,
    offensive_multiplier: float = 1.0,
    defensive_multiplier: float = 1.0,
) -> ActivePokemonState:
    base_stats = pokemon.base_stats or {}
    effects = getattr(pokemon, "effects", None) or {}
    sc = side_conditions or {}

    has_substitute = Effect.SUBSTITUTE in effects
    is_confused = Effect.CONFUSION in effects
    has_leech_seed = Effect.LEECH_SEED in effects
    is_trapped = any(eff in effects for eff in _TRAPPING_EFFECTS)
    has_reflect = (Effect.REFLECT in effects) or (SideCondition.REFLECT in sc)
    has_light_screen = (SideCondition.LIGHT_SCREEN in sc) or (
        _LIGHT_SCREEN_EFFECT is not None and _LIGHT_SCREEN_EFFECT in effects
    )

    return ActivePokemonState(
        species=pokemon.species,
        hp_fraction=float(pokemon.current_hp_fraction),
        types=_normalize_types(pokemon),
        status=_normalize_status(pokemon),
        boosts=dict(pokemon.boosts),
        base_speed=int(base_stats.get("spe", 0)),
        base_hp=int(base_stats.get("hp", 80)),
        base_atk=int(base_stats.get("atk", 80)),
        base_def=int(base_stats.get("def", 80)),
        base_spa=int(base_stats.get("spa", 80)),
        base_spd=int(base_stats.get("spd", 80)),
        level=_extract_level(pokemon),
        offensive_multiplier=float(offensive_multiplier),
        defensive_multiplier=float(defensive_multiplier),
        has_substitute=has_substitute,
        is_confused=is_confused,
        has_leech_seed=has_leech_seed,
        is_trapped=is_trapped,
        has_reflect=has_reflect,
        has_light_screen=has_light_screen,
    )


def _estimate_move_damage(
    move: Move,
    attacker_poke: Pokemon,
    defender_poke: Pokemon,
    attacker_state: ActivePokemonState,
    defender_state: ActivePokemonState,
) -> float:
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
    def_max_hp = max(est_max_hp(defender_state.base_hp, defender_state.level), 1.0)

    if category_name == "status" or type_multiplier == 0.0:
        return 0.0
    if move_id in ("seismictoss", "nightshade"):
        expected_damage = float(attacker_state.level) / def_max_hp
    elif move_id == "sonicboom":
        expected_damage = 20.0 / def_max_hp
    elif move_id == "dragonrage":
        expected_damage = 40.0 / def_max_hp
    elif move_id == "superfang":
        expected_damage = 0.5 * max(0.0, float(defender_state.hp_fraction))
    elif move.base_power > 0:
        is_high_crit = move_id in _HIGH_CRIT_MOVES
        is_self_ko = move_id in {"explosion", "selfdestruct"} or bool(
            getattr(move, "self_destruct", None)
        )
        is_stab = bool(
            move.type is not None
            and move.type in [t for t in attacker_poke.types if t is not None]
        )
        if category_name == "physical":
            atk_eff = est_stat(
                attacker_state.base_atk, attacker_state.level
            ) * _boost_multiplier(attacker_state.boosts.get("atk", 0))
            if (attacker_state.status or "").strip().upper() == "BRN":
                atk_eff *= 0.5
            def_base = est_stat(defender_state.base_def, defender_state.level)
            if is_high_crit:
                def_eff = def_base
            else:
                def_eff = def_base * _boost_multiplier(defender_state.boosts.get("def", 0))
                if defender_state.has_reflect:
                    def_eff *= 2.0
            if is_self_ko:
                def_eff = max(def_eff * 0.5, 1.0)
        else:
            atk_eff = est_stat(
                attacker_state.base_spa, attacker_state.level
            ) * _boost_multiplier(attacker_state.boosts.get("spa", 0))
            def_base = est_stat(defender_state.base_spd, defender_state.level)
            if is_high_crit:
                def_eff = def_base
            else:
                def_eff = def_base * _boost_multiplier(defender_state.boosts.get("spd", 0))
                if defender_state.has_light_screen:
                    def_eff *= 2.0

        lvl = float(attacker_state.level)
        stab = 1.5 if is_stab else 1.0
        crit_mult = 1.8 if is_high_crit else 1.0
        raw_dmg = (
            (
                ((2.0 * lvl / 5.0 + 2.0) * float(move.base_power) * (atk_eff / max(def_eff, 1.0)))
                / 50.0
                + 2.0
            )
            * stab
            * type_multiplier
            * crit_mult
        )
        expected_damage = raw_dmg / def_max_hp
    else:
        expected_damage = 0.0

    return min(1.0, max(0.0, float(expected_damage)))


def _estimate_unrevealed_opp_stab_damage(
    opp_poke: Pokemon,
    my_poke: Pokemon,
    opp_state: ActivePokemonState,
    my_state: ActivePokemonState,
) -> float:
    my_max_hp = max(est_max_hp(my_state.base_hp, my_state.level), 1.0)
    lvl = float(opp_state.level)
    best = 0.0
    for poke_type in opp_poke.types:
        if poke_type is None:
            continue
        type_mult = float(my_poke.damage_multiplier(poke_type))
        if type_mult <= 0.0:
            continue
        if poke_type in _GEN1_SPECIAL_TYPES:
            atk_eff = est_stat(opp_state.base_spa, opp_state.level) * _boost_multiplier(
                opp_state.boosts.get("spa", 0)
            )
            def_eff = est_stat(my_state.base_spd, my_state.level) * _boost_multiplier(
                my_state.boosts.get("spd", 0)
            )
            if my_state.has_light_screen:
                def_eff *= 2.0
        else:
            atk_eff = est_stat(opp_state.base_atk, opp_state.level) * _boost_multiplier(
                opp_state.boosts.get("atk", 0)
            )
            if (opp_state.status or "").strip().upper() == "BRN":
                atk_eff *= 0.5
            def_eff = est_stat(my_state.base_def, my_state.level) * _boost_multiplier(
                my_state.boosts.get("def", 0)
            )
            if my_state.has_reflect:
                def_eff *= 2.0
        raw_dmg = (
            (((2.0 * lvl / 5.0 + 2.0) * 85.0 * (atk_eff / max(def_eff, 1.0))) / 50.0 + 2.0)
            * 1.5
            * type_mult
        )
        est = (raw_dmg / my_max_hp) * 0.85
        if est > best:
            best = est
    return min(1.0, max(0.0, float(best)))


def _extract_move_info(
    move: Move,
    my_active_poke: Pokemon,
    opponent_active_poke: Pokemon,
    my_active_state: ActivePokemonState,
    opp_active_state: ActivePokemonState,
) -> MoveInfo:
    move_id = move.id.lower()
    move_type = move.type.name.lower() if move.type is not None else "normal"
    category_name = (
        move.category.name.lower()
        if isinstance(move.category, MoveCategory)
        else str(move.category).lower()
    )
    type_multiplier = (
        float(opponent_active_poke.damage_multiplier(move))
        if move.type is not None
        else 1.0
    )
    is_stab = bool(
        move.base_power > 0
        and move.type is not None
        and move.type in [t for t in my_active_poke.types if t is not None]
    )
    self_target = _is_self_target(move)
    inflicts_sleep = bool((move.status == Status.SLP) and (not self_target))
    inflicts_paralyze = bool((move.status == Status.PAR) and (not self_target))
    inflicts_other_status = bool(
        (move.status in {Status.BRN, Status.PSN, Status.TOX, Status.FRZ}) and (not self_target)
    )
    is_heal = bool((move.heal is not None and move.heal > 0) or move_id == "rest")
    is_self_boost = bool(
        any(v > 0 for v in (move.self_boost or {}).values())
        or (self_target and any(v > 0 for v in (move.boosts or {}).values()))
    )
    has_priority = _move_priority(move) > 0
    is_self_ko = move_id in {"explosion", "selfdestruct"} or bool(
        getattr(move, "self_destruct", None)
    )

    expected_damage = _estimate_move_damage(
        move,
        my_active_poke,
        opponent_active_poke,
        my_active_state,
        opp_active_state,
    )
    kills_opponent = expected_damage > 0.0 and expected_damage >= float(
        opp_active_state.hp_fraction
    )
    raw_acc = float(move.accuracy)
    acc = min(1.0, max(0.0, raw_acc / 100.0 if raw_acc > 1.0 else raw_acc))
    accuracy_weighted_damage = min(
        1.0,
        max(
            0.0,
            min(expected_damage, max(0.0, float(opp_active_state.hp_fraction))) * acc,
        ),
    )

    current_pp = getattr(move, "current_pp", None)
    max_pp = getattr(move, "max_pp", None)
    if current_pp is not None and max_pp:
        pp_fraction = min(1.0, max(0.0, float(current_pp) / float(max(int(max_pp), 1))))
    else:
        pp_fraction = 1.0

    return MoveInfo(
        id=move.id,
        type=move_type,
        category=cast(MoveCategoryLiteral, category_name),
        base_power=int(move.base_power),
        accuracy=float(move.accuracy),
        type_multiplier=type_multiplier,
        is_stab=is_stab,
        inflicts_sleep=inflicts_sleep,
        inflicts_paralyze=inflicts_paralyze,
        inflicts_other_status=inflicts_other_status,
        is_heal=is_heal,
        is_self_boost=is_self_boost,
        has_priority=has_priority,
        expected_damage=expected_damage,
        is_self_ko=is_self_ko,
        kills_opponent=kills_opponent,
        accuracy_weighted_damage=accuracy_weighted_damage,
        pp_fraction=pp_fraction,
    )


def extract_battle_state(battle: AbstractBattle) -> BattleState:
    """Extrae un `BattleState` serializable a partir de un `AbstractBattle` de `poke-env`."""
    my_active = battle.active_pokemon
    if my_active is None:
        raise ValueError("battle.active_pokemon cannot be None when extracting BattleState.")

    opponent_active = battle.opponent_active_pokemon
    if opponent_active is None:
        raise ValueError("battle.opponent_active_pokemon cannot be None when extracting BattleState.")

    my_off, my_def = compute_bench_multipliers(my_active, opponent_active)
    my_active_state = _extract_active_pokemon(
        my_active,
        side_conditions=getattr(battle, "side_conditions", None),
        offensive_multiplier=my_off,
        defensive_multiplier=my_def,
    )
    opp_active_state = _extract_active_pokemon(
        opponent_active,
        side_conditions=getattr(battle, "opponent_side_conditions", None),
    )

    my_moves = [
        _extract_move_info(
            move,
            my_active,
            opponent_active,
            my_active_state,
            opp_active_state,
        )
        for move in battle.available_moves
    ]

    opp_spe = _effective_speed(opp_active_state)

    available_switches = list(battle.available_switches)
    available_switch_ids = {id(p) for p in available_switches}
    ordered_bench: list[Pokemon] = list(available_switches)
    for bench_pokemon in battle.team.values():
        if bench_pokemon is my_active or id(bench_pokemon) in available_switch_ids:
            continue
        ordered_bench.append(bench_pokemon)

    my_bench: list[BenchPokemonState] = []
    for bench_pokemon in ordered_bench:
        offensive_mult, defensive_mult = compute_bench_multipliers(
            bench_pokemon,
            opponent_active,
        )
        bench_base_spe = int((bench_pokemon.base_stats or {}).get("spe", 0))
        bench_level = _extract_level(bench_pokemon)
        bench_spe = est_stat(bench_base_spe, bench_level) * (
            0.25 if bench_pokemon.status == Status.PAR else 1.0
        )
        if bench_spe > opp_spe:
            bench_outspeeds = 1.0
        elif bench_spe < opp_spe:
            bench_outspeeds = 0.0
        else:
            bench_outspeeds = 0.5

        my_bench.append(
            BenchPokemonState(
                species=bench_pokemon.species,
                hp_fraction=float(bench_pokemon.current_hp_fraction),
                types=_normalize_types(bench_pokemon),
                status=_normalize_status(bench_pokemon),
                fainted=bool(bench_pokemon.fainted),
                offensive_multiplier=float(offensive_mult),
                defensive_multiplier=float(defensive_mult),
                can_switch=id(bench_pokemon) in available_switch_ids,
                bench_outspeeds=bench_outspeeds,
                is_incapacitated=bench_pokemon.status in (Status.SLP, Status.FRZ),
                is_paralyzed=bench_pokemon.status == Status.PAR,
                is_burned_or_poisoned=bench_pokemon.status in {Status.BRN, Status.PSN, Status.TOX},
            )
        )

    opp_moves = list((getattr(opponent_active, "moves", None) or {}).values())
    opp_max_expected_damage = max(
        (
            _estimate_move_damage(
                m,
                opponent_active,
                my_active,
                opp_active_state,
                my_active_state,
            )
            for m in opp_moves
        ),
        default=0.0,
    )
    if len(opp_moves) < 4:
        unrevealed_est = _estimate_unrevealed_opp_stab_damage(
            opponent_active,
            my_active,
            opp_active_state,
            my_active_state,
        )
        opp_max_expected_damage = max(opp_max_expected_damage, unrevealed_est)
    opp_max_expected_damage = min(1.0, max(0.0, float(opp_max_expected_damage)))
    opp_can_ko_me = opp_max_expected_damage > 0.0 and opp_max_expected_damage >= float(
        my_active_state.hp_fraction
    )
    opp_has_revealed_recovery = any(
        (m.heal is not None and m.heal > 0) or m.id.lower() == "rest" for m in opp_moves
    )
    opp_has_revealed_status = any(
        m.status in (Status.SLP, Status.PAR) and not _is_self_target(m) for m in opp_moves
    )

    raw_opp_bench = [
        p for p in battle.opponent_team.values() if p is not opponent_active
    ]
    ordered_opp_bench = sorted(raw_opp_bench, key=lambda p: bool(p.fainted))[:5]
    my_damaging_moves = [
        m for m in (getattr(my_active, "moves", None) or {}).values() if m.base_power > 0
    ]
    my_valid_types = [t for t in my_active.types if t is not None]

    opponent_bench: list[OpponentBenchPokemonState] = []
    for opp_mon in ordered_opp_bench:
        opp_mon_types = [t for t in opp_mon.types if t is not None]
        opp_mon_moves = [
            m for m in (getattr(opp_mon, "moves", None) or {}).values() if m.base_power > 0
        ]
        off_candidates = [float(my_active.damage_multiplier(t)) for t in opp_mon_types]
        off_candidates.extend(float(my_active.damage_multiplier(m)) for m in opp_mon_moves)
        offensive_vs_my_active = max(off_candidates, default=1.0)

        if my_damaging_moves:
            def_candidates = [float(opp_mon.damage_multiplier(m)) for m in my_damaging_moves]
        else:
            def_candidates = [float(opp_mon.damage_multiplier(t)) for t in my_valid_types]
        defensive_vs_my_active = max(def_candidates, default=1.0)

        opp_base_stats = opp_mon.base_stats or {}
        opponent_bench.append(
            OpponentBenchPokemonState(
                species=opp_mon.species,
                hp_fraction=float(opp_mon.current_hp_fraction),
                is_fainted=bool(opp_mon.fainted),
                is_incapacitated=opp_mon.status in (Status.SLP, Status.FRZ),
                is_paralyzed=opp_mon.status == Status.PAR,
                level=_extract_level(opp_mon),
                base_speed=int(opp_base_stats.get("spe", 80)),
                base_hp=int(opp_base_stats.get("hp", 80)),
                offensive_vs_my_active=offensive_vs_my_active,
                defensive_vs_my_active=defensive_vs_my_active,
            )
        )

    total_opp = max(battle.max_team_size or 6, len(battle.opponent_team))
    fainted_opp = sum(1 for p in battle.opponent_team.values() if p.fainted)
    opponent_remaining_pokemon = max(0, total_opp - fainted_opp)
    opp_unrevealed_count = max(0, 6 - len(battle.opponent_team))

    raw_force_switch = battle.force_switch
    force_switch = (
        any(raw_force_switch)
        if isinstance(raw_force_switch, list)
        else bool(raw_force_switch)
    )

    opponent_has_sleep = any(
        (not p.fainted) and (p.status == Status.SLP)
        for p in battle.opponent_team.values()
    )
    opponent_has_freeze = any(
        (not p.fainted) and (p.status == Status.FRZ)
        for p in battle.opponent_team.values()
    )

    my_spe = _effective_speed(my_active_state)
    if my_spe > opp_spe:
        outspeeds = 1.0
    elif my_spe < opp_spe:
        outspeeds = 0.0
    else:
        outspeeds = 0.5

    return BattleState(
        turn=int(battle.turn),
        my_active=my_active_state,
        my_moves=my_moves,
        my_bench=my_bench,
        opponent_active=opp_active_state,
        opponent_remaining_pokemon=opponent_remaining_pokemon,
        force_switch=force_switch,
        opponent_has_sleep=opponent_has_sleep,
        outspeeds=outspeeds,
        opponent_has_freeze=opponent_has_freeze,
        opp_unrevealed_count=opp_unrevealed_count,
        opp_max_expected_damage=opp_max_expected_damage,
        opp_can_ko_me=opp_can_ko_me,
        opp_has_revealed_recovery=opp_has_revealed_recovery,
        opp_has_revealed_status=opp_has_revealed_status,
        opponent_bench=opponent_bench,
    )
