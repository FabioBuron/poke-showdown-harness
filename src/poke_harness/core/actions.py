from __future__ import annotations

from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder

ACTION_SPACE_SIZE = 9
_NUM_MOVE_SLOTS = 4
_NUM_SWITCH_SLOTS = 5


def _is_force_switch(battle: AbstractBattle) -> bool:
    raw = battle.force_switch
    return any(raw) if isinstance(raw, list) else bool(raw)


def get_action_mask(battle: AbstractBattle) -> list[bool]:
    """Return a 9-element boolean mask of legal actions for the current battle state."""
    force_switch = _is_force_switch(battle)
    num_moves = 0 if force_switch else min(len(battle.available_moves), _NUM_MOVE_SLOTS)
    num_switches = min(len(battle.available_switches), _NUM_SWITCH_SLOTS)

    move_mask = [i < num_moves for i in range(_NUM_MOVE_SLOTS)]
    switch_mask = [i < num_switches for i in range(_NUM_SWITCH_SLOTS)]
    return move_mask + switch_mask


def get_legal_action_ids(battle: AbstractBattle) -> list[str]:
    """Return canonical string IDs for all legal actions in the current battle state."""
    action_ids: list[str] = []
    if not _is_force_switch(battle):
        for move in battle.available_moves[:_NUM_MOVE_SLOTS]:
            action_ids.append(f"move:{move.id}")
    for pokemon in battle.available_switches[:_NUM_SWITCH_SLOTS]:
        action_ids.append(f"switch:{pokemon.species}")
    return action_ids


def action_index_to_order(battle: AbstractBattle, action_idx: int) -> BattleOrder:
    """Translate a 0..8 action index into a validated BattleOrder."""
    if isinstance(action_idx, bool) or not isinstance(action_idx, int):
        raise ValueError(
            f"action_idx must be an int, got {type(action_idx).__name__}: {action_idx!r}"
        )
    if action_idx < 0 or action_idx >= ACTION_SPACE_SIZE:
        raise ValueError(
            f"action_idx {action_idx} is out of range [0, {ACTION_SPACE_SIZE - 1}]"
        )

    if action_idx < _NUM_MOVE_SLOTS:
        if _is_force_switch(battle):
            raise ValueError(
                f"Cannot select move slot {action_idx} while force_switch is active"
            )
        available_moves = battle.available_moves[:_NUM_MOVE_SLOTS]
        if action_idx >= len(available_moves):
            raise ValueError(
                f"Move slot {action_idx} is not available (only {len(available_moves)} moves available)"
            )
        return Player.create_order(available_moves[action_idx])

    switch_idx = action_idx - _NUM_MOVE_SLOTS
    available_switches = battle.available_switches[:_NUM_SWITCH_SLOTS]
    if switch_idx >= len(available_switches):
        raise ValueError(
            f"Switch slot {action_idx} (bench index {switch_idx}) is not available "
            f"(only {len(available_switches)} switches available)"
        )
    return Player.create_order(available_switches[switch_idx])


def action_id_to_order(battle: AbstractBattle, action_id: str) -> BattleOrder:
    """Translate a canonical action ID ('move:<id>' or 'switch:<species>') into a BattleOrder."""
    if not isinstance(action_id, str) or ":" not in action_id:
        raise ValueError(
            f"Malformed action_id {action_id!r}; expected 'move:<id>' or 'switch:<species>'"
        )

    kind, target = action_id.split(":", 1)
    if not target:
        raise ValueError(
            f"Malformed action_id {action_id!r}; missing target after ':'"
        )

    if kind == "move":
        if _is_force_switch(battle):
            raise ValueError(
                f"Cannot use move action {action_id!r} while force_switch is active"
            )
        for move in battle.available_moves[:_NUM_MOVE_SLOTS]:
            if move.id == target:
                return Player.create_order(move)
        raise ValueError(f"Move {target!r} is not available in the current turn")

    if kind == "switch":
        for pokemon in battle.available_switches[:_NUM_SWITCH_SLOTS]:
            if pokemon.species == target:
                return Player.create_order(pokemon)
        raise ValueError(f"Switch target {target!r} is not available in the current turn")

    raise ValueError(
        f"Unknown action_id prefix {kind!r} in {action_id!r}; expected 'move' or 'switch'"
    )
