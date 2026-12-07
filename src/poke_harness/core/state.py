from __future__ import annotations

from typing import Literal, cast

from poke_env.battle import AbstractBattle, Move, MoveCategory, Pokemon, Status, Target
from pydantic import BaseModel


MoveCategoryLiteral = Literal["physical", "special", "status"]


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
    offensive_multiplier: float = 1.0
    defensive_multiplier: float = 1.0


class BenchPokemonState(BaseModel):
    species: str
    hp_fraction: float
    types: list[str]
    status: str | None
    fainted: bool
    offensive_multiplier: float
    defensive_multiplier: float
    can_switch: bool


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


def _boost_multiplier(stage: int) -> float:
    stage = max(-6, min(6, int(stage)))
    return (2.0 + stage) / 2.0 if stage >= 0 else 2.0 / (2.0 - stage)


def _effective_speed(active: ActivePokemonState) -> float:
    spe_boost = _boost_multiplier(active.boosts.get("spe", 0))
    par_mult = 0.25 if active.status == "par" else 1.0
    return float(active.base_speed) * spe_boost * par_mult


def _extract_active_pokemon(
    pokemon: Pokemon,
    *,
    offensive_multiplier: float = 1.0,
    defensive_multiplier: float = 1.0,
) -> ActivePokemonState:
    base_stats = pokemon.base_stats or {}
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
        offensive_multiplier=float(offensive_multiplier),
        defensive_multiplier=float(defensive_multiplier),
    )


def _extract_move_info(
    move: Move,
    my_active_poke: Pokemon,
    opponent_active_poke: Pokemon,
    my_active_state: ActivePokemonState,
    opp_active_state: ActivePokemonState,
) -> MoveInfo:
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
    is_heal = bool((move.heal is not None and move.heal > 0) or move.id == "rest")
    is_self_boost = bool(
        any(v > 0 for v in (move.self_boost or {}).values())
        or (self_target and any(v > 0 for v in (move.boosts or {}).values()))
    )
    has_priority = _move_priority(move) > 0

    if category_name == "status" or move.base_power <= 0:
        expected_damage = 0.0
    else:
        if category_name == "physical":
            atk_eff = float(my_active_state.base_atk) * _boost_multiplier(
                my_active_state.boosts.get("atk", 0)
            )
            def_eff = float(opp_active_state.base_def) * _boost_multiplier(
                opp_active_state.boosts.get("def", 0)
            )
        else:
            atk_eff = float(my_active_state.base_spa) * _boost_multiplier(
                my_active_state.boosts.get("spa", 0)
            )
            def_eff = float(opp_active_state.base_spd) * _boost_multiplier(
                opp_active_state.boosts.get("spd", 0)
            )
        raw = (
            float(move.base_power)
            * (1.5 if is_stab else 1.0)
            * type_multiplier
            * (atk_eff / max(def_eff, 1.0))
            / 300.0
        )
        expected_damage = min(1.0, max(0.0, float(raw)))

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
        offensive_multiplier=my_off,
        defensive_multiplier=my_def,
    )
    opp_active_state = _extract_active_pokemon(opponent_active)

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

    my_bench: list[BenchPokemonState] = []
    for bench_pokemon in battle.team.values():
        if bench_pokemon is my_active:
            continue
        offensive_mult, defensive_mult = compute_bench_multipliers(
            bench_pokemon,
            opponent_active,
        )
        my_bench.append(
            BenchPokemonState(
                species=bench_pokemon.species,
                hp_fraction=float(bench_pokemon.current_hp_fraction),
                types=_normalize_types(bench_pokemon),
                status=_normalize_status(bench_pokemon),
                fainted=bool(bench_pokemon.fainted),
                offensive_multiplier=float(offensive_mult),
                defensive_multiplier=float(defensive_mult),
                can_switch=bench_pokemon in battle.available_switches,
            )
        )

    total_opp = max(battle.max_team_size or 6, len(battle.opponent_team))
    fainted_opp = sum(1 for p in battle.opponent_team.values() if p.fainted)
    opponent_remaining_pokemon = max(0, total_opp - fainted_opp)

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

    my_spe = _effective_speed(my_active_state)
    opp_spe = _effective_speed(opp_active_state)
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
    )
