from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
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

from poke_harness.core.gen1_physics import (
    GEN1_SPECIAL_TYPES as _GEN1_SPECIAL_TYPES,
    HIGH_CRIT_MOVES as _HIGH_CRIT_MOVES,
    boost_multiplier as _boost_multiplier,
    est_max_hp,
    est_stat,
    estimate_move_damage_core,
    estimate_move_damage_from_pokemon,
    extract_level as _extract_level,
)
from poke_harness.core.gen1_randbats import (
    compute_belief_features,
    compute_bench_threat_beliefs,
    get_species_move_pool,
    normalize_id,
)

MoveCategoryLiteral = Literal["physical", "special", "status"]

HISTORY_SLOTS: int = 4
HISTORY_FEAT_DIM: int = 12
_MAX_TRACKED_BATTLES: int = 2048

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
_RECOVERY_MOVE_IDS = frozenset({"recover", "softboiled", "rest"})
_PARTIAL_TRAP_MOVE_IDS = frozenset({"wrap", "clamp", "firespin", "bind"})
_POISON_STATUS_MOVE_IDS = frozenset({"poisonpowder", "poisongas", "toxic"})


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
    status_move_blocked: bool = False
    heal_net_gain: float = 0.0
    is_partial_trap: bool = False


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
    prob_sleep: float = 0.0
    prob_para: float = 0.0
    prob_explosion: float = 0.0
    prob_recovery: float = 0.0
    prob_setup: float = 0.0
    prob_freeze_ice: float = 0.0
    expected_unrevealed_max_dmg: float = 0.0
    revealed_moves: list[str] = Field(default_factory=list)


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
    opp_expected_damage_vs_bench: float = 0.0
    bench_max_expected_damage_vs_opp: float = 0.0
    bench_is_safe_pivot: bool = False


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
    prob_sleep: float = 0.0
    prob_para: float = 0.0
    prob_explosion: float = 0.0
    prob_recovery: float = 0.0
    prob_setup: float = 0.0
    prob_freeze_ice: float = 0.0
    revealed_moves: list[str] = Field(default_factory=list)


class HistoryTurnState(BaseModel):
    exists: float = 1.0
    my_was_switch: float = 0.0
    my_used_status: float = 0.0
    my_used_recovery: float = 0.0
    my_dmg_dealt_frac: float = 0.0
    opp_was_switch: float = 0.0
    opp_used_status: float = 0.0
    opp_used_recovery: float = 0.0
    opp_dmg_dealt_frac: float = 0.0
    my_fainted_event: float = 0.0
    opp_fainted_event: float = 0.0
    status_inflicted_event: float = 0.0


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
    my_sleep_turns_norm: float = 0.0
    opp_sleep_turns_norm: float = 0.0
    my_toxic_counter_norm: float = 0.0
    opp_toxic_counter_norm: float = 0.0
    opp_must_recharge: bool = False
    my_consecutive_switches_norm: float = 0.0
    history: list[HistoryTurnState] = Field(default_factory=list)


@dataclass
class _TurnSnapshot:
    turn: int
    force_switch: bool
    my_mon: Pokemon | None
    my_species_norm: str
    my_hp: float
    my_status: str | None
    my_fainted: bool
    my_move_pps: dict[str, int]
    my_fainted_count: int
    my_team_hps: dict[int, float]
    my_team_statuses: dict[int, str | None]
    opp_mon: Pokemon | None
    opp_species_norm: str
    opp_hp: float
    opp_status: str | None
    opp_fainted: bool
    opp_move_pps: dict[str, int]
    opp_fainted_count: int
    opp_team_hps: dict[int, float]
    opp_team_statuses: dict[int, str | None]


@dataclass
class _BattleMemory:
    last_turn: int = -1
    my_sleep_turns: int = 0
    opp_sleep_turns: int = 0
    my_toxic_turns: int = 0
    opp_toxic_turns: int = 0
    my_consecutive_switches: int = 0
    opp_must_recharge: bool = False
    history: deque[HistoryTurnState] = field(
        default_factory=lambda: deque(maxlen=HISTORY_SLOTS)
    )
    last_snapshot: _TurnSnapshot | None = None


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _is_same_pokemon(
    curr_mon: Pokemon,
    curr_species_norm: str,
    prev_mon: Pokemon | None,
    prev_species_norm: str,
    team_values: list[Pokemon],
) -> bool:
    if prev_mon is None:
        return False
    if curr_mon is prev_mon:
        return True
    if curr_species_norm != prev_species_norm:
        return False
    # If the previous instance is still present in team, a distinct instance is a different mon.
    if any(p is prev_mon for p in team_values):
        return False
    return True


def _snapshot_move_pps(pokemon: Pokemon) -> dict[str, int]:
    pps: dict[str, int] = {}
    moves = getattr(pokemon, "moves", None) or {}
    for move in moves.values():
        m_id = normalize_id(getattr(move, "id", ""))
        pp = getattr(move, "current_pp", None)
        if m_id and pp is not None:
            pps[m_id] = int(pp)
    return pps


def _detect_used_move(
    pokemon: Pokemon,
    prev_pps: dict[str, int],
) -> Move | None:
    moves = getattr(pokemon, "moves", None) or {}
    for move in moves.values():
        m_id = normalize_id(getattr(move, "id", ""))
        curr_pp = getattr(move, "current_pp", None)
        if m_id and curr_pp is not None and m_id in prev_pps:
            if int(curr_pp) < prev_pps[m_id]:
                return move
    last_move = getattr(pokemon, "last_move", None)
    if isinstance(last_move, Move):
        return last_move
    return None


def _is_status_inflicting_move(move: Move | None) -> bool:
    if move is None:
        return False
    status = getattr(move, "status", None)
    if status is None or _is_self_target(move):
        return False
    return status in {Status.SLP, Status.PAR, Status.BRN, Status.PSN, Status.TOX, Status.FRZ}


def _is_recovery_move(move: Move | None) -> bool:
    if move is None:
        return False
    m_id = normalize_id(getattr(move, "id", ""))
    heal = getattr(move, "heal", None)
    return bool((heal is not None and heal > 0) or m_id in _RECOVERY_MOVE_IDS)


def _opp_last_move_id(opp_active: Pokemon) -> str:
    last_move = getattr(opp_active, "last_move", None)
    if isinstance(last_move, Move):
        return normalize_id(last_move.id)
    if isinstance(last_move, str):
        return normalize_id(last_move)
    moves = getattr(opp_active, "moves", None) or {}
    for move in moves.values():
        if getattr(move, "is_last_used", False):
            return normalize_id(getattr(move, "id", ""))
    return ""


class BattleHistoryTracker:
    """Bounded per-battle temporal memory for Gen 1 counters and 4-turn history."""

    def __init__(self, max_battles: int = _MAX_TRACKED_BATTLES) -> None:
        if max_battles < 1:
            raise ValueError(f"max_battles must be >= 1, got {max_battles}")
        self.max_battles = max_battles
        self._battles: OrderedDict[str, _BattleMemory] = OrderedDict()

    def __len__(self) -> int:
        return len(self._battles)

    def cleanup(self, battle_tag: str | None) -> None:
        """Remove tracked state for ``battle_tag`` if present."""
        if battle_tag:
            self._battles.pop(battle_tag, None)

    def clear(self) -> None:
        """Clear all tracked battle memories."""
        self._battles.clear()

    def _get_or_create(self, battle_tag: str) -> _BattleMemory:
        mem = self._battles.get(battle_tag)
        if mem is None:
            mem = _BattleMemory()
            self._battles[battle_tag] = mem
            while len(self._battles) > self.max_battles:
                self._battles.popitem(last=False)
        else:
            self._battles.move_to_end(battle_tag)
        return mem

    @staticmethod
    def _update_counter(
        prev_count: int,
        is_active_condition: bool,
        same_mon: bool,
        had_condition: bool,
        turn_advanced: bool,
        *,
        reset_on_switch: bool,
    ) -> int:
        if not is_active_condition:
            return 0
        if reset_on_switch and not same_mon:
            return 1
        if turn_advanced:
            if same_mon and had_condition:
                return prev_count + 1
            return 1
        return prev_count if prev_count > 0 else 1

    def update(
        self,
        battle: AbstractBattle,
        my_active: Pokemon,
        opp_active: Pokemon,
        force_switch: bool,
    ) -> tuple[float, float, float, float, bool, float, list[HistoryTurnState]]:
        """Update and return temporal counters + 4-turn sliding history for ``battle``."""
        tag = str(getattr(battle, "battle_tag", None) or "__default__")
        turn = int(getattr(battle, "turn", 0) or 0)
        mem = self._get_or_create(tag)

        # Reset memory if turn counter went backwards (e.g. reused battle_tag in tests).
        if mem.last_turn >= 0 and turn < mem.last_turn:
            mem = _BattleMemory()
            self._battles[tag] = mem

        my_team = list((getattr(battle, "team", None) or {}).values())
        opp_team = list((getattr(battle, "opponent_team", None) or {}).values())

        my_species_norm = normalize_id(my_active.species)
        opp_species_norm = normalize_id(opp_active.species)
        my_status = _normalize_status(my_active)
        opp_status = _normalize_status(opp_active)
        my_hp = _clip01(float(my_active.current_hp_fraction))
        opp_hp = _clip01(float(opp_active.current_hp_fraction))
        my_fainted = bool(getattr(my_active, "fainted", False) or my_hp <= 0.0)
        opp_fainted = bool(getattr(opp_active, "fainted", False) or opp_hp <= 0.0)
        my_fainted_count = sum(1 for p in my_team if getattr(p, "fainted", False))
        opp_fainted_count = sum(1 for p in opp_team if getattr(p, "fainted", False))

        curr_snapshot = _TurnSnapshot(
            turn=turn,
            force_switch=force_switch,
            my_mon=my_active,
            my_species_norm=my_species_norm,
            my_hp=my_hp,
            my_status=my_status,
            my_fainted=my_fainted,
            my_move_pps=_snapshot_move_pps(my_active),
            my_fainted_count=my_fainted_count,
            my_team_hps={id(p): _clip01(float(p.current_hp_fraction)) for p in my_team},
            my_team_statuses={id(p): _normalize_status(p) for p in my_team},
            opp_mon=opp_active,
            opp_species_norm=opp_species_norm,
            opp_hp=opp_hp,
            opp_status=opp_status,
            opp_fainted=opp_fainted,
            opp_move_pps=_snapshot_move_pps(opp_active),
            opp_fainted_count=opp_fainted_count,
            opp_team_hps={id(p): _clip01(float(p.current_hp_fraction)) for p in opp_team},
            opp_team_statuses={id(p): _normalize_status(p) for p in opp_team},
        )

        same_turn = mem.last_turn == turn and mem.last_snapshot is not None
        if same_turn:
            opp_must_recharge = bool(getattr(opp_active, "must_recharge", False)) or mem.opp_must_recharge
            my_slp_sc = int(getattr(my_active, "status_counter", 0) or 0)
            opp_slp_sc = int(getattr(opp_active, "status_counter", 0) or 0)
            my_slp_turns = (
                (my_slp_sc if my_slp_sc > 0 else mem.my_sleep_turns)
                if my_status == "slp"
                else 0
            )
            opp_slp_turns = (
                (opp_slp_sc if opp_slp_sc > 0 else mem.opp_sleep_turns)
                if opp_status == "slp"
                else 0
            )
            my_tox_turns = (
                (my_slp_sc if my_slp_sc > 0 else mem.my_toxic_turns)
                if my_status == "tox"
                else 0
            )
            opp_tox_turns = (
                (opp_slp_sc if opp_slp_sc > 0 else mem.opp_toxic_turns)
                if opp_status == "tox"
                else 0
            )
            return (
                min(my_slp_turns, 7) / 7.0,
                min(opp_slp_turns, 7) / 7.0,
                min(my_tox_turns, 6) / 6.0,
                min(opp_tox_turns, 6) / 6.0,
                opp_must_recharge,
                min(mem.my_consecutive_switches, 6) / 6.0,
                list(mem.history),
            )

        prev = mem.last_snapshot
        turn_advanced = prev is not None and turn > prev.turn

        my_same_mon = (
            _is_same_pokemon(
                my_active, my_species_norm, prev.my_mon, prev.my_species_norm, my_team
            )
            if prev is not None
            else True
        )
        opp_same_mon = (
            _is_same_pokemon(
                opp_active, opp_species_norm, prev.opp_mon, prev.opp_species_norm, opp_team
            )
            if prev is not None
            else True
        )

        # Update temporal counters
        mem.my_sleep_turns = self._update_counter(
            mem.my_sleep_turns,
            my_status == "slp",
            my_same_mon,
            prev is not None and prev.my_status == "slp",
            turn_advanced,
            reset_on_switch=True,
        )
        mem.opp_sleep_turns = self._update_counter(
            mem.opp_sleep_turns,
            opp_status == "slp",
            opp_same_mon,
            prev is not None and prev.opp_status == "slp",
            turn_advanced,
            reset_on_switch=True,
        )
        mem.my_toxic_turns = self._update_counter(
            mem.my_toxic_turns,
            my_status == "tox",
            my_same_mon,
            prev is not None and prev.my_status == "tox",
            turn_advanced,
            reset_on_switch=True,
        )
        mem.opp_toxic_turns = self._update_counter(
            mem.opp_toxic_turns,
            opp_status == "tox",
            opp_same_mon,
            prev is not None and prev.opp_status == "tox",
            turn_advanced,
            reset_on_switch=True,
        )

        # Evaluate transition from prev -> curr
        if prev is not None and turn_advanced:
            prev_my_mon_fainted = prev.my_fainted or (
                prev.my_mon is not None and bool(getattr(prev.my_mon, "fainted", False))
            )
            prev_opp_mon_fainted = prev.opp_fainted or (
                prev.opp_mon is not None and bool(getattr(prev.opp_mon, "fainted", False))
            )

            my_voluntary_switch = (
                not my_same_mon and not prev_my_mon_fainted and not prev.force_switch
            )
            opp_voluntary_switch = not opp_same_mon and not prev_opp_mon_fainted

            if my_voluntary_switch:
                mem.my_consecutive_switches += 1
            else:
                mem.my_consecutive_switches = 0

            my_fainted_event = (
                prev_my_mon_fainted or my_fainted or (my_fainted_count > prev.my_fainted_count)
            )
            opp_fainted_event = (
                prev_opp_mon_fainted or opp_fainted or (opp_fainted_count > prev.opp_fainted_count)
            )

            my_used_move = (
                None if my_voluntary_switch else _detect_used_move(my_active, prev.my_move_pps)
            )
            opp_used_move = (
                None if opp_voluntary_switch else _detect_used_move(opp_active, prev.opp_move_pps)
            )

            # Damage dealt fractions
            if opp_same_mon:
                my_dmg_dealt = _clip01(prev.opp_hp - opp_hp)
            elif prev_opp_mon_fainted:
                my_dmg_dealt = _clip01(prev.opp_hp)
            else:
                prev_incoming_hp = prev.opp_team_hps.get(id(opp_active), 1.0)
                my_dmg_dealt = _clip01(prev_incoming_hp - opp_hp)

            if my_same_mon:
                opp_dmg_dealt = _clip01(prev.my_hp - my_hp)
            elif prev_my_mon_fainted:
                opp_dmg_dealt = _clip01(prev.my_hp)
            else:
                prev_my_incoming_hp = prev.my_team_hps.get(id(my_active), my_hp)
                opp_dmg_dealt = _clip01(prev_my_incoming_hp - my_hp)

            # Status / recovery usage detection
            my_inflicted_status = (
                opp_same_mon
                and prev.opp_status is None
                and opp_status not in (None, "fnt")
            )
            opp_inflicted_status = (
                my_same_mon
                and prev.my_status is None
                and my_status not in (None, "fnt")
            )
            any_new_team_status = any(
                (
                    prev.my_team_statuses.get(id(p)) is None
                    and _normalize_status(p) not in (None, "fnt")
                )
                for p in my_team
            ) or any(
                (
                    prev.opp_team_statuses.get(id(p)) is None
                    and _normalize_status(p) not in (None, "fnt")
                )
                for p in opp_team
            )
            status_inflicted_event = (
                my_inflicted_status or opp_inflicted_status or any_new_team_status
            )

            my_used_status = (
                (not my_voluntary_switch)
                and (_is_status_inflicting_move(my_used_move) or my_inflicted_status)
            )
            opp_used_status = (
                (not opp_voluntary_switch)
                and (_is_status_inflicting_move(opp_used_move) or opp_inflicted_status)
            )

            my_healed = my_same_mon and (my_hp > prev.my_hp + 1e-6)
            opp_healed = opp_same_mon and (opp_hp > prev.opp_hp + 1e-6)
            my_used_recovery = (
                (not my_voluntary_switch)
                and (_is_recovery_move(my_used_move) or my_healed)
            )
            opp_used_recovery = (
                (not opp_voluntary_switch)
                and (_is_recovery_move(opp_used_move) or opp_healed)
            )

            # Hyper Beam recharge detection on the just-finished turn
            opp_hb_id = _opp_last_move_id(opp_active)
            opp_used_hb_pp = (
                "hyperbeam" in prev.opp_move_pps
                and curr_snapshot.opp_move_pps.get("hyperbeam", prev.opp_move_pps["hyperbeam"])
                < prev.opp_move_pps["hyperbeam"]
            )
            opp_used_hb_now = (
                opp_same_mon
                and not opp_voluntary_switch
                and opp_hb_id == "hyperbeam"
                and (opp_used_hb_pp or not mem.opp_must_recharge)
            )
            no_ko_on_my_active = not prev_my_mon_fainted and not my_fainted
            raw_must_recharge = bool(getattr(opp_active, "must_recharge", False))
            mem.opp_must_recharge = raw_must_recharge or (
                opp_used_hb_now and no_ko_on_my_active
            )

            mem.history.appendleft(
                HistoryTurnState(
                    exists=1.0,
                    my_was_switch=1.0 if my_voluntary_switch else 0.0,
                    my_used_status=1.0 if my_used_status else 0.0,
                    my_used_recovery=1.0 if my_used_recovery else 0.0,
                    my_dmg_dealt_frac=my_dmg_dealt,
                    opp_was_switch=1.0 if opp_voluntary_switch else 0.0,
                    opp_used_status=1.0 if opp_used_status else 0.0,
                    opp_used_recovery=1.0 if opp_used_recovery else 0.0,
                    opp_dmg_dealt_frac=opp_dmg_dealt,
                    my_fainted_event=1.0 if my_fainted_event else 0.0,
                    opp_fainted_event=1.0 if opp_fainted_event else 0.0,
                    status_inflicted_event=1.0 if status_inflicted_event else 0.0,
                )
            )
        else:
            # First observed turn for this battle_tag
            mem.opp_must_recharge = bool(getattr(opp_active, "must_recharge", False))

        mem.last_turn = turn
        mem.last_snapshot = curr_snapshot

        my_slp_sc = int(getattr(my_active, "status_counter", 0) or 0)
        opp_slp_sc = int(getattr(opp_active, "status_counter", 0) or 0)
        my_slp_turns = (
            (my_slp_sc if my_slp_sc > 0 else mem.my_sleep_turns)
            if my_status == "slp"
            else 0
        )
        opp_slp_turns = (
            (opp_slp_sc if opp_slp_sc > 0 else mem.opp_sleep_turns)
            if opp_status == "slp"
            else 0
        )
        my_tox_turns = (
            (my_slp_sc if my_slp_sc > 0 else mem.my_toxic_turns)
            if my_status == "tox"
            else 0
        )
        opp_tox_turns = (
            (opp_slp_sc if opp_slp_sc > 0 else mem.opp_toxic_turns)
            if opp_status == "tox"
            else 0
        )

        return (
            min(my_slp_turns, 7) / 7.0,
            min(opp_slp_turns, 7) / 7.0,
            min(my_tox_turns, 6) / 6.0,
            min(opp_tox_turns, 6) / 6.0,
            bool(mem.opp_must_recharge),
            min(mem.my_consecutive_switches, 6) / 6.0,
            list(mem.history),
        )


_DEFAULT_HISTORY_TRACKER = BattleHistoryTracker()


def cleanup_battle_history(battle_tag: str | None) -> None:
    """Release tracked history state for a finished battle."""
    _DEFAULT_HISTORY_TRACKER.cleanup(battle_tag)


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
    return estimate_move_damage_core(
        move,
        attacker_poke,
        defender_poke,
        attacker_level=attacker_state.level,
        attacker_base_atk=attacker_state.base_atk,
        attacker_base_spa=attacker_state.base_spa,
        attacker_boosts=attacker_state.boosts,
        attacker_status=attacker_state.status,
        defender_level=defender_state.level,
        defender_base_hp=defender_state.base_hp,
        defender_base_def=defender_state.base_def,
        defender_base_spd=defender_state.base_spd,
        defender_boosts=defender_state.boosts,
        defender_hp_fraction=defender_state.hp_fraction,
        defender_has_reflect=defender_state.has_reflect,
        defender_has_light_screen=defender_state.has_light_screen,
        attacker_base_speed=(
            attacker_state.base_speed if attacker_state.base_speed > 0 else None
        ),
    )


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


def _effective_speed(active: ActivePokemonState) -> float:
    spe_boost = _boost_multiplier(active.boosts.get("spe", 0))
    status = (active.status or "").strip().upper()
    par_mult = 0.25 if status == "PAR" else 1.0
    return est_stat(active.base_speed, active.level) * spe_boost * par_mult


def _extract_move_info(
    move: Move,
    my_active_poke: Pokemon,
    opponent_active_poke: Pokemon,
    my_active_state: ActivePokemonState,
    opp_active_state: ActivePokemonState,
    *,
    opponent_has_sleep: bool = False,
    opp_max_expected_damage: float = 0.0,
) -> MoveInfo:
    move_id = move.id.lower()
    norm_move_id = normalize_id(move_id)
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
    is_heal = bool((move.heal is not None and move.heal > 0) or norm_move_id == "rest")
    is_self_boost = bool(
        any(v > 0 for v in (move.self_boost or {}).values())
        or (self_target and any(v > 0 for v in (move.boosts or {}).values()))
    )
    has_priority = _move_priority(move) > 0
    is_self_ko = norm_move_id in {"explosion", "selfdestruct"} or bool(
        getattr(move, "self_destruct", None)
    )

    is_non_self_status = (
        inflicts_sleep or inflicts_paralyze or inflicts_other_status
    ) and norm_move_id != "rest"
    if is_non_self_status:
        opp_types = set(opp_active_state.types)
        type_immune = (
            norm_move_id == "thunderwave" and "ground" in opp_types
        ) or (norm_move_id in _POISON_STATUS_MOVE_IDS and "poison" in opp_types)
        status_move_blocked = bool(
            (opp_active_state.status is not None)
            or (inflicts_sleep and opponent_has_sleep)
            or type_immune
        )
    else:
        status_move_blocked = False

    if is_heal:
        my_hp = _clip01(float(my_active_state.hp_fraction))
        heal_amount = (1.0 - my_hp) if norm_move_id == "rest" else min(0.5, 1.0 - my_hp)
        opp_threat_dmg = max(
            float(opp_max_expected_damage),
            float(opp_active_state.expected_unrevealed_max_dmg),
        )
        heal_net_gain = _clip01(heal_amount - opp_threat_dmg)
    else:
        heal_net_gain = 0.0

    is_partial_trap = norm_move_id in _PARTIAL_TRAP_MOVE_IDS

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
        status_move_blocked=status_move_blocked,
        heal_net_gain=heal_net_gain,
        is_partial_trap=is_partial_trap,
    )


def _compute_bench_tactical_metrics(
    bench_pokemon: Pokemon,
    opponent_active: Pokemon | None,
    opp_moves: list[Move],
    opp_revealed_ids: set[str],
    opp_active_state: ActivePokemonState,
    opp_in_priors: bool,
) -> tuple[float, float]:
    """Return ``(opp_expected_damage_vs_bench, bench_max_expected_damage_vs_opp)``."""
    bench_hp = float(bench_pokemon.current_hp_fraction)
    if bool(bench_pokemon.fainted) or opponent_active is None or bench_hp <= 0.0:
        return 0.0, 0.0

    revealed_dmg = max(
        (
            estimate_move_damage_from_pokemon(
                m,
                opponent_active,
                bench_pokemon,
                defender_has_reflect=False,
                defender_has_light_screen=False,
            )
            for m in opp_moves
        ),
        default=0.0,
    )
    if opp_in_priors:
        bench_beliefs = compute_belief_features(
            opponent_active.species,
            opp_revealed_ids,
            opp_pokemon=opponent_active,
            my_active=bench_pokemon,
            my_has_reflect=False,
            my_has_light_screen=False,
        )
        unrevealed_dmg = float(bench_beliefs["expected_unrevealed_max_dmg"])
    elif len(opp_moves) < 4:
        bench_stats = bench_pokemon.base_stats or {}
        bench_as_active = ActivePokemonState(
            species=bench_pokemon.species,
            hp_fraction=bench_hp,
            types=_normalize_types(bench_pokemon),
            status=_normalize_status(bench_pokemon),
            boosts={},
            base_speed=int(bench_stats.get("spe", 80)),
            base_hp=int(bench_stats.get("hp", 80)),
            base_atk=int(bench_stats.get("atk", 80)),
            base_def=int(bench_stats.get("def", 80)),
            base_spa=int(bench_stats.get("spa", 80)),
            base_spd=int(bench_stats.get("spd", 80)),
            level=_extract_level(bench_pokemon),
            has_reflect=False,
            has_light_screen=False,
        )
        unrevealed_dmg = _estimate_unrevealed_opp_stab_damage(
            opponent_active,
            bench_pokemon,
            opp_active_state,
            bench_as_active,
        )
    else:
        unrevealed_dmg = 0.0

    opp_expected_damage_vs_bench = _clip01(max(revealed_dmg, unrevealed_dmg))

    bench_moves = (getattr(bench_pokemon, "moves", None) or {}).values()
    bench_max_expected_damage_vs_opp = _clip01(
        max(
            (
                estimate_move_damage_from_pokemon(
                    m,
                    bench_pokemon,
                    opponent_active,
                    defender_has_reflect=opp_active_state.has_reflect,
                    defender_has_light_screen=opp_active_state.has_light_screen,
                )
                for m in bench_moves
            ),
            default=0.0,
        )
    )
    return opp_expected_damage_vs_bench, bench_max_expected_damage_vs_opp


def extract_battle_state(
    battle: AbstractBattle,
    *,
    tracker: BattleHistoryTracker | None = None,
) -> BattleState:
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

    opp_moves = list((getattr(opponent_active, "moves", None) or {}).values())
    opp_revealed_ids = {m.id for m in opp_moves if getattr(m, "id", None)}
    opp_revealed_moves = sorted(
        {norm for m_id in opp_revealed_ids if (norm := normalize_id(m_id))}
    )
    opp_beliefs = compute_belief_features(
        opponent_active.species,
        opp_revealed_ids,
        opp_pokemon=opponent_active,
        my_active=my_active,
        my_has_reflect=my_active_state.has_reflect,
        my_has_light_screen=my_active_state.has_light_screen,
    )
    opp_active_state = opp_active_state.model_copy(
        update={**opp_beliefs, "revealed_moves": opp_revealed_moves}
    )

    opponent_has_sleep = any(
        (not p.fainted) and (p.status == Status.SLP)
        for p in battle.opponent_team.values()
    )
    opponent_has_freeze = any(
        (not p.fainted) and (p.status == Status.FRZ)
        for p in battle.opponent_team.values()
    )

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

    my_moves = [
        _extract_move_info(
            move,
            my_active,
            opponent_active,
            my_active_state,
            opp_active_state,
            opponent_has_sleep=opponent_has_sleep,
            opp_max_expected_damage=opp_max_expected_damage,
        )
        for move in battle.available_moves
    ]

    opp_spe = _effective_speed(opp_active_state)
    opp_in_priors = bool(get_species_move_pool(opponent_active.species))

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

        opp_dmg_vs_bench, bench_dmg_vs_opp = _compute_bench_tactical_metrics(
            bench_pokemon,
            opponent_active,
            opp_moves,
            opp_revealed_ids,
            opp_active_state,
            opp_in_priors,
        )
        bench_hp = float(bench_pokemon.current_hp_fraction)
        bench_fainted = bool(bench_pokemon.fainted)
        bench_can_switch = id(bench_pokemon) in available_switch_ids
        bench_is_incapacitated = bench_pokemon.status in (Status.SLP, Status.FRZ)
        bench_is_safe_pivot = (
            (not bench_fainted)
            and bench_can_switch
            and (not bench_is_incapacitated)
            and (opp_dmg_vs_bench < bench_hp * 0.45)
        )

        my_bench.append(
            BenchPokemonState(
                species=bench_pokemon.species,
                hp_fraction=bench_hp,
                types=_normalize_types(bench_pokemon),
                status=_normalize_status(bench_pokemon),
                fainted=bench_fainted,
                offensive_multiplier=float(offensive_mult),
                defensive_multiplier=float(defensive_mult),
                can_switch=bench_can_switch,
                bench_outspeeds=bench_outspeeds,
                is_incapacitated=bench_is_incapacitated,
                is_paralyzed=bench_pokemon.status == Status.PAR,
                is_burned_or_poisoned=bench_pokemon.status in {Status.BRN, Status.PSN, Status.TOX},
                opp_expected_damage_vs_bench=opp_dmg_vs_bench,
                bench_max_expected_damage_vs_opp=bench_dmg_vs_opp,
                bench_is_safe_pivot=bench_is_safe_pivot,
            )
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
        opp_mon_all_moves = list((getattr(opp_mon, "moves", None) or {}).values())
        opp_mon_moves = [m for m in opp_mon_all_moves if m.base_power > 0]
        off_candidates = [float(my_active.damage_multiplier(t)) for t in opp_mon_types]
        off_candidates.extend(float(my_active.damage_multiplier(m)) for m in opp_mon_moves)
        offensive_vs_my_active = max(off_candidates, default=1.0)

        if my_damaging_moves:
            def_candidates = [float(opp_mon.damage_multiplier(m)) for m in my_damaging_moves]
        else:
            def_candidates = [float(opp_mon.damage_multiplier(t)) for t in my_valid_types]
        defensive_vs_my_active = max(def_candidates, default=1.0)

        opp_mon_revealed = {m.id for m in opp_mon_all_moves if getattr(m, "id", None)}
        opp_mon_revealed_moves = sorted(
            {norm for m_id in opp_mon_revealed if (norm := normalize_id(m_id))}
        )
        opp_mon_beliefs = compute_bench_threat_beliefs(opp_mon.species, opp_mon_revealed)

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
                revealed_moves=opp_mon_revealed_moves,
                **opp_mon_beliefs,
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

    my_spe = _effective_speed(my_active_state)
    if my_spe > opp_spe:
        outspeeds = 1.0
    elif my_spe < opp_spe:
        outspeeds = 0.0
    else:
        outspeeds = 0.5

    active_tracker = tracker if tracker is not None else _DEFAULT_HISTORY_TRACKER
    (
        my_sleep_turns_norm,
        opp_sleep_turns_norm,
        my_toxic_counter_norm,
        opp_toxic_counter_norm,
        opp_must_recharge,
        my_consecutive_switches_norm,
        history,
    ) = active_tracker.update(battle, my_active, opponent_active, force_switch)

    if bool(getattr(battle, "finished", False)):
        active_tracker.cleanup(getattr(battle, "battle_tag", None))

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
        my_sleep_turns_norm=my_sleep_turns_norm,
        opp_sleep_turns_norm=opp_sleep_turns_norm,
        my_toxic_counter_norm=my_toxic_counter_norm,
        opp_toxic_counter_norm=opp_toxic_counter_norm,
        opp_must_recharge=opp_must_recharge,
        my_consecutive_switches_norm=my_consecutive_switches_norm,
        history=history,
    )
