from __future__ import annotations

from typing import Literal, cast

from poke_env.battle import AbstractBattle, Move, MoveCategory, Pokemon
from pydantic import BaseModel


MoveCategoryLiteral = Literal["physical", "special", "status"]


class MoveInfo(BaseModel):
    id: str
    type: str
    category: MoveCategoryLiteral
    base_power: int
    accuracy: float
    type_multiplier: float


class ActivePokemonState(BaseModel):
    species: str
    hp_fraction: float
    types: list[str]
    status: str | None
    boosts: dict[str, int]


class BenchPokemonState(BaseModel):
    species: str
    hp_fraction: float
    types: list[str]
    status: str | None
    fainted: bool
    offensive_multiplier: float
    defensive_multiplier: float


class BattleState(BaseModel):
    turn: int
    my_active: ActivePokemonState
    my_moves: list[MoveInfo]
    my_bench: list[BenchPokemonState]
    opponent_active: ActivePokemonState
    opponent_remaining_pokemon: int
    force_switch: bool


def compute_bench_multipliers(
    bench_pokemon: Pokemon,
    opponent_active: Pokemon,
) -> tuple[float, float]:
    """Calcula los multiplicadores de tipo ofensivo y defensivo de un Pokémon de banca frente al activo rival.

    Args:
        bench_pokemon: Pokémon en la banca del jugador.
            Atributos/métodos relevantes de `poke-env`:
            - `bench_pokemon.moves.values()`: movimientos conocidos del Pokémon, cada uno con
              `.base_power`, `.category` (`MoveCategory`) y `.type` (`PokemonType`).
            - `bench_pokemon.types`: lista de `PokemonType` del Pokémon.
            - `bench_pokemon.damage_multiplier(type_or_move)`: multiplicador de daño recibido
              al recibir un movimiento o tipo concreto según la tabla de tipos de su generación.
        opponent_active: Pokémon activo actual del oponente.
            Atributos/métodos relevantes de `poke-env`:
            - `opponent_active.types`: lista de `PokemonType` del rival.
            - `opponent_active.damage_multiplier(type_or_move)`: multiplicador de daño que
              recibiría el rival frente a un movimiento o tipo de `bench_pokemon`.
            - `opponent_active.moves.values()`: movimientos observados del rival.

    Returns:
        Tupla `(offensive_multiplier, defensive_multiplier)` donde:
        - `offensive_multiplier`: mejor multiplicador ofensivo potencial de `bench_pokemon`
          contra `opponent_active` (por ejemplo, considerando sus movimientos de daño o sus tipos).
        - `defensive_multiplier`: peor multiplicador defensivo de `bench_pokemon` al recibir
          ataques del `opponent_active` (por ejemplo, según los tipos o movimientos del rival).
    """
    # TODO: Implementar cálculo de multiplicadores ofensivo y defensivo
    raise NotImplementedError


def _normalize_types(pokemon: Pokemon) -> list[str]:
    return [t.name.lower() for t in pokemon.types if t is not None]


def _normalize_status(pokemon: Pokemon) -> str | None:
    return pokemon.status.name.lower() if pokemon.status is not None else None


def _extract_active_pokemon(pokemon: Pokemon) -> ActivePokemonState:
    return ActivePokemonState(
        species=pokemon.species,
        hp_fraction=float(pokemon.current_hp_fraction),
        types=_normalize_types(pokemon),
        status=_normalize_status(pokemon),
        boosts=dict(pokemon.boosts),
    )


def _extract_move_info(move: Move, opponent_active: Pokemon) -> MoveInfo:
    move_type = move.type.name.lower() if move.type is not None else "normal"
    category_name = (
        move.category.name.lower()
        if isinstance(move.category, MoveCategory)
        else str(move.category).lower()
    )
    type_multiplier = (
        float(opponent_active.damage_multiplier(move))
        if move.type is not None
        else 1.0
    )
    return MoveInfo(
        id=move.id,
        type=move_type,
        category=cast(MoveCategoryLiteral, category_name),
        base_power=int(move.base_power),
        accuracy=float(move.accuracy),
        type_multiplier=type_multiplier,
    )


def extract_battle_state(battle: AbstractBattle) -> BattleState:
    """Extrae un `BattleState` serializable a partir de un `AbstractBattle` de `poke-env`."""
    my_active = battle.active_pokemon
    if my_active is None:
        raise ValueError("battle.active_pokemon cannot be None when extracting BattleState.")

    opponent_active = battle.opponent_active_pokemon
    if opponent_active is None:
        raise ValueError("battle.opponent_active_pokemon cannot be None when extracting BattleState.")

    my_moves = [
        _extract_move_info(move, opponent_active)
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

    return BattleState(
        turn=int(battle.turn),
        my_active=_extract_active_pokemon(my_active),
        my_moves=my_moves,
        my_bench=my_bench,
        opponent_active=_extract_active_pokemon(opponent_active),
        opponent_remaining_pokemon=opponent_remaining_pokemon,
        force_switch=force_switch,
    )
