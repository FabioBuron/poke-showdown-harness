"""Multi-shard parallel Showdown rollout workers and coordinator for PPO training."""

from __future__ import annotations

import asyncio
import gc
import math
import multiprocessing as mp
import os
import random
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle, Pokemon
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import (
    ActorCriticNet,
    EntityTransformerNet,
    PolicyNet,
    SlotActorCriticNet,
    atomic_backup_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.features import (
    encode_battle_state_for_dim,
    encode_privileged_opponent_team,
)
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    cleanup_battle_history,
    extract_battle_state,
)
from poke_harness.core.gen1_physics import extract_level as _extract_level
from poke_harness.training.ppo import (
    PPOTrainer,
    RolloutBuffer,
    compute_turn_reward,
)
from poke_harness.training.selfplay import (
    SelfPlayPoolPlayer,
    SnapshotPool,
    clone_state_dict_cpu,
)

DEFAULT_BATTLE_FORMAT = "gen1randombattle"

EpisodePayload = dict[str, np.ndarray]


def parse_showdown_ports(ports_str: str) -> list[int]:
    """Parse and validate a comma-separated list of unique TCP ports."""
    if not isinstance(ports_str, str) or not ports_str.strip():
        raise ValueError("--showdown-ports must be a non-empty comma-separated list of ports.")
    raw_parts = [part.strip() for part in ports_str.split(",")]
    if any(not part for part in raw_parts):
        raise ValueError(f"Invalid --showdown-ports value: {ports_str!r}")
    ports: list[int] = []
    for part in raw_parts:
        try:
            port = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid port {part!r} in --showdown-ports") from exc
        if port <= 0 or port > 65535:
            raise ValueError(f"Port {port} out of valid range 1..65535")
        if port in ports:
            raise ValueError(f"Duplicate port {port} in --showdown-ports")
        ports.append(port)
    return ports


def compute_linear_scale(
    start: float,
    end: float,
    completed_episodes: int,
    total_episodes: int,
) -> float:
    """Linearly interpolate a scalar schedule from ``start`` to ``end``."""
    progress = min(1.0, max(0.0, completed_episodes / max(1, total_episodes)))
    return float(start + progress * (end - start))


def extract_model_spec(model: PolicyNet) -> dict[str, Any]:
    """Extract a serializable architecture spec dict from a ``PolicyNet``."""
    if isinstance(model, EntityTransformerNet):
        return {
            "arch": "transformer",
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ffn_dim": model.ffn_dim,
            "context_dim": model.context_dim,
            "move_slots": model.move_slots,
            "move_dim": model.move_dim,
            "bench_slots": model.bench_slots,
            "bench_dim": model.bench_dim,
            "opp_bench_slots": model.opp_bench_slots,
            "opp_bench_dim": model.opp_bench_dim,
            "history_slots": model.history_slots,
            "history_dim": model.history_dim,
            "use_privileged_critic": model.use_privileged_critic,
            "priv_slots": model.priv_slots,
            "priv_dim": model.priv_dim,
            "use_attn_pool": model.use_attn_pool,
            "use_swiglu": model.use_swiglu,
            "use_aux_heads": model.use_aux_heads,
        }
    if isinstance(model, SlotActorCriticNet):
        return {
            "arch": "slot",
            "hidden_dim": model.hidden_dim,
            "context_dim": model.context_dim,
            "move_slots": model.move_slots,
            "move_dim": model.move_dim,
            "bench_slots": model.bench_slots,
            "bench_dim": model.bench_dim,
            "opp_bench_slots": model.opp_bench_slots,
            "opp_bench_dim": model.opp_bench_dim,
            "history_slots": model.history_slots,
            "history_dim": model.history_dim,
        }
    if isinstance(model, ActorCriticNet):
        return {
            "arch": "mlp",
            "input_dim": model.input_dim,
            "action_dim": model.action_dim,
            "hidden_sizes": list(model.hidden_sizes),
        }
    raise TypeError(f"Unsupported PolicyNet type: {type(model)!r}")


def build_model_from_spec(spec: dict[str, Any], device: str = "cpu") -> PolicyNet:
    """Reconstruct a ``PolicyNet`` from ``extract_model_spec`` output."""
    arch = spec["arch"]
    if arch == "transformer":
        return EntityTransformerNet(
            d_model=spec["d_model"],
            n_heads=spec["n_heads"],
            n_layers=spec["n_layers"],
            ffn_dim=spec.get("ffn_dim"),
            context_dim=spec["context_dim"],
            move_slots=spec["move_slots"],
            move_dim=spec["move_dim"],
            bench_slots=spec["bench_slots"],
            bench_dim=spec["bench_dim"],
            opp_bench_slots=spec["opp_bench_slots"],
            opp_bench_dim=spec["opp_bench_dim"],
            history_slots=spec.get("history_slots", 0),
            history_dim=spec.get("history_dim", 0),
            use_privileged_critic=spec.get("use_privileged_critic", False),
            priv_slots=spec["priv_slots"],
            priv_dim=spec["priv_dim"],
            use_attn_pool=spec.get("use_attn_pool", False),
            use_swiglu=spec.get("use_swiglu", False),
            use_aux_heads=spec.get("use_aux_heads", False),
        ).to(device)
    if arch == "slot":
        return SlotActorCriticNet(
            hidden_dim=spec["hidden_dim"],
            context_dim=spec["context_dim"],
            move_slots=spec["move_slots"],
            move_dim=spec["move_dim"],
            bench_slots=spec["bench_slots"],
            bench_dim=spec["bench_dim"],
            opp_bench_slots=spec.get("opp_bench_slots", 0),
            opp_bench_dim=spec.get("opp_bench_dim", 0),
            history_slots=spec.get("history_slots", 0),
            history_dim=spec.get("history_dim", 0),
        ).to(device)
    if arch == "mlp":
        return ActorCriticNet(
            input_dim=spec["input_dim"],
            action_dim=spec["action_dim"],
            hidden_sizes=tuple(spec["hidden_sizes"]),
        ).to(device)
    raise ValueError(f"Unsupported architecture in model spec: {arch!r}")


def _empty_active_pokemon() -> ActivePokemonState:
    return ActivePokemonState(
        species="unknown",
        hp_fraction=0.0,
        types=[],
        status=None,
        boosts={},
        base_speed=0,
    )


def _pokemon_to_bench_state(pokemon: Pokemon) -> BenchPokemonState:
    return BenchPokemonState(
        species=pokemon.species,
        hp_fraction=float(pokemon.current_hp_fraction),
        types=[t.name.lower() for t in pokemon.types if t is not None],
        status=pokemon.status.name.lower() if pokemon.status is not None else None,
        fainted=bool(pokemon.fainted),
        offensive_multiplier=0.0,
        defensive_multiplier=1.0,
        can_switch=False,
    )


def extract_final_battle_state(battle: AbstractBattle) -> BattleState:
    """Extract ``BattleState`` at battle end, handling None active Pokemon gracefully."""
    if battle.active_pokemon is not None and battle.opponent_active_pokemon is not None:
        return extract_battle_state(battle)

    my_active_poke = battle.active_pokemon
    opp_active_poke = battle.opponent_active_pokemon

    my_active = (
        ActivePokemonState(
            species=my_active_poke.species,
            hp_fraction=float(my_active_poke.current_hp_fraction),
            types=[t.name.lower() for t in my_active_poke.types if t is not None],
            status=(
                my_active_poke.status.name.lower()
                if my_active_poke.status is not None
                else None
            ),
            boosts=dict(my_active_poke.boosts),
            base_speed=int((my_active_poke.base_stats or {}).get("spe", 0)),
            level=_extract_level(my_active_poke),
        )
        if my_active_poke is not None
        else _empty_active_pokemon()
    )

    opponent_active = (
        ActivePokemonState(
            species=opp_active_poke.species,
            hp_fraction=float(opp_active_poke.current_hp_fraction),
            types=[t.name.lower() for t in opp_active_poke.types if t is not None],
            status=(
                opp_active_poke.status.name.lower()
                if opp_active_poke.status is not None
                else None
            ),
            boosts=dict(opp_active_poke.boosts),
            base_speed=int((opp_active_poke.base_stats or {}).get("spe", 0)),
            level=_extract_level(opp_active_poke),
        )
        if opp_active_poke is not None
        else _empty_active_pokemon()
    )

    my_bench = [
        _pokemon_to_bench_state(p)
        for p in battle.team.values()
        if p is not my_active_poke
    ]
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
        my_active=my_active,
        my_moves=[],
        my_bench=my_bench,
        opponent_active=opponent_active,
        opponent_remaining_pokemon=opponent_remaining_pokemon,
        force_switch=force_switch,
    )


def pack_episode(
    transitions: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float, bool]
    ],
) -> EpisodePayload:
    """Pack a list of transitions into contiguous NumPy arrays for IPC transport."""
    return {
        "obs": np.stack([t[0] for t in transitions]).astype(np.float32, copy=False),
        "priv_obs": np.stack([t[1] for t in transitions]).astype(np.float32, copy=False),
        "masks": np.stack([t[2] for t in transitions]).astype(bool, copy=False),
        "actions": np.asarray([t[3] for t in transitions], dtype=np.int64),
        "log_probs": np.asarray([t[4] for t in transitions], dtype=np.float32),
        "rewards": np.asarray([t[5] for t in transitions], dtype=np.float32),
        "values": np.asarray([t[6] for t in transitions], dtype=np.float32),
        "dones": np.asarray([t[7] for t in transitions], dtype=bool),
    }


def append_episode_to_buffer(buffer: RolloutBuffer, episode: EpisodePayload) -> None:
    """Append a packed episode trajectory to ``RolloutBuffer`` preserving boundaries."""
    obs = episode["obs"]
    priv_obs = episode["priv_obs"]
    masks = episode["masks"]
    actions = episode["actions"]
    log_probs = episode["log_probs"]
    rewards = episode["rewards"]
    values = episode["values"]
    dones = episode["dones"]
    for idx in range(len(rewards)):
        buffer.add(
            obs[idx],
            masks[idx],
            int(actions[idx]),
            float(log_probs[idx]),
            float(rewards[idx]),
            float(values[idx]),
            bool(dones[idx]),
            priv_obs=priv_obs[idx],
        )


class RolloutWorkerPlayer(Player):
    """CPU-inference poke-env Player collecting finished episode trajectories on a worker."""

    def __init__(
        self,
        model: PolicyNet,
        *,
        shaping_weight: float = 1.0,
        pbrs_mode: str = "basic",
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.model.eval()
        self.shaping_weight = float(shaping_weight)
        self.pbrs_mode = str(pbrs_mode)
        self.current_pbrs_scale = 1.0
        self._current_opponent: Player | None = None
        self._pending: dict[
            str,
            tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, BattleState],
        ] = {}
        self._trajectories: dict[
            str,
            list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float, bool]],
        ] = {}
        self.completed_episodes: list[EpisodePayload] = []
        self.chunk_wins = 0
        self.chunk_games = 0
        super().__init__(**kwargs)

    def reset_chunk(self, pbrs_scale: float, opponent: Player) -> None:
        """Reset per-chunk accumulators before running a batch of battles."""
        self.current_pbrs_scale = float(pbrs_scale)
        self._current_opponent = opponent
        self.completed_episodes = []
        self.chunk_wins = 0
        self.chunk_games = 0

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        curr_state = extract_battle_state(battle)
        obs = encode_battle_state_for_dim(curr_state, self.model.feature_dim)
        opp_battle = (
            self._current_opponent.battles.get(battle.battle_tag)
            if self._current_opponent is not None
            else None
        )
        priv_obs = encode_privileged_opponent_team(battle, opp_battle)
        mask = np.asarray(get_action_mask(battle), dtype=bool)

        pending = self._pending.pop(battle.battle_tag, None)
        if pending is not None:
            (
                prev_obs,
                prev_priv_obs,
                prev_mask,
                prev_action,
                prev_log_prob,
                prev_value,
                prev_state,
            ) = pending
            reward = compute_turn_reward(
                prev_state,
                curr_state,
                battle_finished=False,
                won=None,
                shaping_weight=self.shaping_weight,
                shaping_scale=self.current_pbrs_scale,
                pbrs_mode=self.pbrs_mode,
            )
            self._trajectories.setdefault(battle.battle_tag, []).append(
                (
                    prev_obs,
                    prev_priv_obs,
                    prev_mask,
                    prev_action,
                    prev_log_prob,
                    reward,
                    prev_value,
                    False,
                )
            )

        if not mask.any():
            return self.choose_random_move(battle)

        self.model.eval()
        with torch.inference_mode():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            priv_obs_t = torch.as_tensor(priv_obs, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
            action_t, log_prob_t, value_t = self.model.act(
                obs_t,
                mask_t,
                deterministic=False,
                privileged_x=priv_obs_t,
            )

        action_idx = int(action_t.item())
        self._pending[battle.battle_tag] = (
            obs,
            priv_obs,
            mask,
            action_idx,
            float(log_prob_t.item()),
            float(value_t.item()),
            curr_state,
        )
        return action_index_to_order(battle, action_idx)

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        super()._battle_finished_callback(battle)
        try:
            self.chunk_games += 1
            if battle.won is True:
                self.chunk_wins += 1

            pending = self._pending.pop(battle.battle_tag, None)
            traj = self._trajectories.pop(battle.battle_tag, [])
            if pending is not None:
                (
                    prev_obs,
                    prev_priv_obs,
                    prev_mask,
                    prev_action,
                    prev_log_prob,
                    prev_value,
                    prev_state,
                ) = pending
                final_state = extract_final_battle_state(battle)
                reward = compute_turn_reward(
                    prev_state,
                    final_state,
                    battle_finished=True,
                    won=battle.won,
                    shaping_weight=self.shaping_weight,
                    shaping_scale=self.current_pbrs_scale,
                    pbrs_mode=self.pbrs_mode,
                )
                traj.append(
                    (
                        prev_obs,
                        prev_priv_obs,
                        prev_mask,
                        prev_action,
                        prev_log_prob,
                        reward,
                        prev_value,
                        True,
                    )
                )
            elif traj and not traj[-1][7]:
                (
                    last_obs,
                    last_priv_obs,
                    last_mask,
                    last_action,
                    last_log_prob,
                    last_reward,
                    last_value,
                    _,
                ) = traj[-1]
                terminal_bonus = (
                    1.0 if battle.won is True else (-1.0 if battle.won is False else 0.0)
                )
                traj[-1] = (
                    last_obs,
                    last_priv_obs,
                    last_mask,
                    last_action,
                    last_log_prob,
                    float(last_reward + terminal_bonus),
                    last_value,
                    True,
                )

            if traj:
                self.completed_episodes.append(pack_episode(traj))
        finally:
            cleanup_battle_history(getattr(battle, "battle_tag", None))


def _configure_worker_cpu_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _build_worker_accounts(worker_id: int, opponent_mode: str) -> tuple[
    AccountConfiguration,
    AccountConfiguration,
    AccountConfiguration | None,
]:
    tag = uuid.uuid4().hex[:6]
    prefix = f"W{worker_id}"
    tr_acc = AccountConfiguration(f"{prefix}Tr{tag}"[:18], None)
    if opponent_mode == "selfplay":
        an_acc = AccountConfiguration(f"{prefix}An{tag}"[:18], None)
        sp_acc = AccountConfiguration(f"{prefix}Sp{tag}"[:18], None)
        return tr_acc, an_acc, sp_acc
    op_acc = AccountConfiguration(f"{prefix}Op{tag}"[:18], None)
    return tr_acc, op_acc, None


def _prune_finished_battles(*players: Player | None) -> None:
    for player in players:
        if player is not None and hasattr(player, "_battles"):
            finished_tags = [tag for tag, b in player._battles.items() if b.finished]
            for tag in finished_tags:
                player._battles.pop(tag, None)
                cleanup_battle_history(tag)


def showdown_rollout_worker(
    worker_id: int,
    port: int,
    cmd_conn: Connection,
    res_conn: Connection,
    config: dict[str, Any],
) -> None:
    """Persistent CPU worker process running Showdown battles against shard ``port``."""
    _configure_worker_cpu_threads()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        model = build_model_from_spec(config["model_spec"], device="cpu")
        model.load_state_dict(config["initial_state_dict"])
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        server_config = ServerConfiguration(
            websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
            authentication_url=LocalhostServerConfiguration.authentication_url,
        )
        opponent_mode = str(config["opponent_mode"])
        max_concurrent = int(config["max_concurrent"])
        battle_format = str(config.get("battle_format", DEFAULT_BATTLE_FORMAT))
        tr_acc, op1_acc, op2_acc = _build_worker_accounts(worker_id, opponent_mode)

        rollout_player = RolloutWorkerPlayer(
            model=model,
            shaping_weight=float(config["shaping_weight"]),
            pbrs_mode=str(config.get("pbrs_mode", "basic")),
            battle_format=battle_format,
            server_configuration=server_config,
            account_configuration=tr_acc,
            max_concurrent_battles=max_concurrent,
        )

        anchor_opponent: Player | None = None
        pool_opponent: SelfPlayPoolPlayer | None = None
        fixed_opponent: Player | None = None
        if opponent_mode == "selfplay":
            assert op2_acc is not None
            anchor_opponent = SimpleHeuristicsPlayer(
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=op1_acc,
                max_concurrent_battles=max_concurrent,
            )
            pool_opponent = SelfPlayPoolPlayer(
                model=model,
                deterministic=bool(config.get("selfplay_deterministic", False)),
                device="cpu",
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=op2_acc,
                max_concurrent_battles=max_concurrent,
            )
        elif opponent_mode == "random":
            fixed_opponent = RandomPlayer(
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=op1_acc,
                max_concurrent_battles=max_concurrent,
            )
        elif opponent_mode == "heuristic":
            fixed_opponent = SimpleHeuristicsPlayer(
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=op1_acc,
                max_concurrent_battles=max_concurrent,
            )
        elif opponent_mode.startswith("nn:"):
            opp_ckpt_path = opponent_mode[len("nn:") :]
            if not opp_ckpt_path or not Path(opp_ckpt_path).is_file():
                raise ValueError(
                    f"NN opponent checkpoint not found: {opp_ckpt_path!r}"
                )
            opp_model = load_checkpoint(opp_ckpt_path, device="cpu")
            opp_model.eval()
            for param in opp_model.parameters():
                param.requires_grad_(False)
            fixed_opponent = SelfPlayPoolPlayer(
                model=opp_model,
                deterministic=True,
                device="cpu",
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=op1_acc,
                max_concurrent_battles=max_concurrent,
            )
        else:
            raise ValueError(f"Unsupported opponent_mode={opponent_mode!r}")

        seed_cache: dict[str, PolicyNet] = {}
        cached_policy_version = int(config.get("policy_version", 0))

        res_conn.send(("ready", worker_id))

        while True:
            cmd, payload = cmd_conn.recv()
            if cmd == "stop":
                break
            if cmd != "run_chunk":
                raise ValueError(f"Unknown worker command: {cmd!r}")

            policy_ver = int(payload["policy_version"])
            new_sd = payload.get("policy_state_dict")
            if new_sd is not None and policy_ver != cached_policy_version:
                model.load_state_dict(new_sd)
                model.eval()
                for param in model.parameters():
                    param.requires_grad_(False)
                cached_policy_version = policy_ver

            opp_kind = str(payload["opp_kind"])
            snap_tag: str | None = payload.get("snap_tag")
            snap_source = payload.get("snap_source")

            if opponent_mode == "selfplay":
                if opp_kind == "anchor":
                    assert anchor_opponent is not None
                    chunk_opponent: Player = anchor_opponent
                else:
                    assert pool_opponent is not None
                    assert snap_source is not None
                    src_type, src_val = snap_source
                    if src_type == "state_dict":
                        pool_opponent.load_snapshot(src_val)
                    elif src_type == "seed_path":
                        seed_model = seed_cache.get(src_val)
                        if seed_model is None:
                            seed_model = load_checkpoint(src_val, device="cpu")
                            seed_model.eval()
                            for param in seed_model.parameters():
                                param.requires_grad_(False)
                            seed_cache[src_val] = seed_model
                        pool_opponent.set_external_model(seed_model)
                    else:
                        raise ValueError(f"Unknown snap_source type: {src_type!r}")
                    chunk_opponent = pool_opponent
            else:
                assert fixed_opponent is not None
                chunk_opponent = fixed_opponent

            chunk_n = int(payload["chunk_n"])
            pbrs_scale = float(payload["pbrs_scale"])
            rollout_player.reset_chunk(pbrs_scale, chunk_opponent)
            loop.run_until_complete(
                rollout_player.battle_against(chunk_opponent, n_battles=chunk_n)
            )
            _prune_finished_battles(
                rollout_player, anchor_opponent, pool_opponent, fixed_opponent
            )
            gc.collect()

            res_conn.send(
                (
                    "chunk_done",
                    {
                        "episodes": rollout_player.completed_episodes,
                        "wins": rollout_player.chunk_wins,
                        "games": rollout_player.chunk_games,
                        "opp_kind": opp_kind,
                        "snap_tag": snap_tag,
                    },
                )
            )
    except BaseException:
        try:
            res_conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            loop.close()
        except Exception:
            pass


@dataclass
class _WorkerHandle:
    worker_id: int
    port: int
    proc: Any
    cmd_conn: Connection
    res_conn: Connection
    last_sent_version: int = -1
    busy: bool = False


class ParallelRolloutCoordinator:
    """Coordinates ``K`` CPU rollout workers and runs centralized PPO updates on learner device."""

    def __init__(
        self,
        *,
        ports: list[int],
        trainer: PPOTrainer,
        total_episodes: int,
        rollout_steps: int,
        max_concurrent: int,
        opponent: str,
        save_path: str | Path,
        save_every: int = 50,
        backup_dir: str | Path | None = None,
        initial_lr: float | None = None,
        min_lr: float | None = None,
        pbrs_start: float = 1.0,
        pbrs_end: float = 1.0,
        entropy_start: float | None = None,
        entropy_end: float | None = None,
        kl_ref_start: float | None = None,
        kl_ref_end: float | None = None,
        selfplay_chunk: int = 100,
        anchor_prob: float = 0.25,
        snapshot_every: int = 500,
        pool_size: int = 12,
        latest_prob: float = 0.5,
        pool_mode: str = "pfsp",
        pfsp_power: float = 2.0,
        selfplay_deterministic: bool = False,
        seed_pool: list[str] | None = None,
        battle_format: str = DEFAULT_BATTLE_FORMAT,
        log_interval: int | None = None,
        worker_target: Callable[..., None] | None = None,
        seed: int | None = None,
    ) -> None:
        if not ports:
            raise ValueError("ports must not be empty")
        self.ports = list(ports)
        self.trainer = trainer
        self.total_episodes = int(total_episodes)
        self.rollout_steps = int(rollout_steps)
        self.max_concurrent = int(max_concurrent)
        self.opponent = str(opponent)
        if self.opponent.startswith("nn:"):
            opp_ckpt = self.opponent[len("nn:") :]
            if not opp_ckpt or not Path(opp_ckpt).is_file():
                raise ValueError(f"NN opponent checkpoint not found: {opp_ckpt!r}")
        self.save_path = Path(save_path)
        self.save_every = int(save_every)
        self.backup_dir = backup_dir
        self.initial_lr = float(
            trainer.config.lr if initial_lr is None else initial_lr
        )
        self.min_lr = float(self.initial_lr if min_lr is None else min_lr)
        self.current_lr = self.initial_lr
        self.pbrs_start = float(pbrs_start)
        self.pbrs_end = float(pbrs_end)
        self.current_pbrs_scale = self.pbrs_start
        self.entropy_start = float(
            trainer.config.entropy_coef if entropy_start is None else entropy_start
        )
        self.entropy_end = None if entropy_end is None else float(entropy_end)
        self.kl_ref_start = float(
            trainer.config.kl_ref_coef if kl_ref_start is None else kl_ref_start
        )
        self.kl_ref_end = None if kl_ref_end is None else float(kl_ref_end)
        self.selfplay_chunk = int(selfplay_chunk)
        self.anchor_prob = float(anchor_prob)
        self.snapshot_every = int(snapshot_every)
        self.pool_size = int(pool_size)
        self.latest_prob = float(latest_prob)
        self.pool_mode = str(pool_mode)
        self.pfsp_power = float(pfsp_power)
        self.selfplay_deterministic = bool(selfplay_deterministic)
        self.seed_pool = list(seed_pool or [])
        self.battle_format = str(battle_format)
        self.worker_target = worker_target or showdown_rollout_worker
        self.rng = random.Random(seed)

        if log_interval is not None:
            self.log_interval = max(1, int(log_interval))
        elif self.total_episodes <= 10:
            self.log_interval = 1
        elif self.total_episodes >= 1000:
            self.log_interval = (
                self.save_every
                if self.save_every > 0
                else max(50, self.total_episodes // 20)
            )
        else:
            self.log_interval = min(50, self.save_every) if self.save_every > 0 else 50

        self.buffer = RolloutBuffer()
        self.episodes_finished = 0
        self.episodes_dispatched = 0
        self.total_wins = 0
        self.updates_completed = 0
        self.policy_version = 0
        self._recent_wins: deque[int] = deque(maxlen=50)
        self._anchor_wins: deque[int] = deque(maxlen=100)
        self._pool_wins: deque[int] = deque(maxlen=100)
        self.last_metrics: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "total_loss": 0.0,
            "kl_ref": 0.0,
            "approx_kl": 0.0,
            "aux_loss": 0.0,
        }

        self.pool: SnapshotPool | None = None
        self._seed_tag_to_path: dict[str, str] = {}
        if self.opponent == "selfplay":
            self.pool = SnapshotPool(
                max_size=self.pool_size,
                latest_prob=self.latest_prob,
                mode=self.pool_mode,
                pfsp_power=self.pfsp_power,
            )
            seen_seed_tags: dict[str, int] = {}
            for sp_path in self.seed_pool:
                base_name = Path(sp_path).name
                count = seen_seed_tags.get(base_name, 0) + 1
                seen_seed_tags[base_name] = count
                seed_tag = (
                    f"seed:{base_name}" if count == 1 else f"seed:{base_name}#{count}"
                )
                self._seed_tag_to_path[seed_tag] = str(sp_path)
                # Store lightweight CPU placeholder marker in pool; workers load by path.
                self.pool.add(
                    {"__seed_marker__": torch.tensor([1.0])},
                    tag=seed_tag,
                    pinned=True,
                )
            self.pool.add(
                clone_state_dict_cpu(self.trainer.model.state_dict()),
                tag="ep0_init",
                pinned=True,
            )

    def _apply_linear_lr(self) -> float:
        progress = min(1.0, max(0.0, self.episodes_finished / max(1, self.total_episodes)))
        lr = self.initial_lr + progress * (self.min_lr - self.initial_lr)
        for param_group in self.trainer.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_lr = float(lr)
        return self.current_lr

    def _apply_schedules(self) -> None:
        self._apply_linear_lr()
        if self.entropy_end is not None:
            self.trainer.config.entropy_coef = compute_linear_scale(
                self.entropy_start,
                self.entropy_end,
                self.episodes_finished,
                self.total_episodes,
            )
        if self.kl_ref_end is not None:
            self.trainer.config.kl_ref_coef = compute_linear_scale(
                self.kl_ref_start,
                self.kl_ref_end,
                self.episodes_finished,
                self.total_episodes,
            )

    def _run_update(self) -> dict[str, float]:
        self._apply_schedules()
        metrics = self.trainer.update(self.buffer, last_value=0.0)
        self.buffer.clear()
        self.last_metrics = metrics
        self.updates_completed += 1
        self.policy_version += 1
        return metrics

    def _next_chunk_assignment(
        self,
        cpu_state_dict: dict[str, torch.Tensor],
        worker: _WorkerHandle,
    ) -> dict[str, Any]:
        remaining = self.total_episodes - self.episodes_dispatched
        base_chunk = self.selfplay_chunk if self.opponent == "selfplay" else max(self.max_concurrent, 25)
        fair_cap = max(1, math.ceil(remaining / len(self.ports)))
        chunk_n = min(base_chunk, fair_cap, remaining)
        self.episodes_dispatched += chunk_n

        snap_tag: str | None = None
        snap_source: tuple[str, Any] | None = None
        if self.opponent == "selfplay":
            assert self.pool is not None
            if self.rng.random() < self.anchor_prob:
                opp_kind = "anchor"
            else:
                snap_tag, snap_entry = self.pool.sample(self.rng)
                opp_kind = "pool"
                if snap_tag in self._seed_tag_to_path:
                    snap_source = ("seed_path", self._seed_tag_to_path[snap_tag])
                else:
                    assert isinstance(snap_entry, dict)
                    snap_source = ("state_dict", snap_entry)
        else:
            opp_kind = "fixed"

        send_sd = (
            cpu_state_dict if worker.last_sent_version != self.policy_version else None
        )
        worker.last_sent_version = self.policy_version
        return {
            "chunk_n": chunk_n,
            "pbrs_scale": self.current_pbrs_scale,
            "opp_kind": opp_kind,
            "snap_tag": snap_tag,
            "snap_source": snap_source,
            "policy_version": self.policy_version,
            "policy_state_dict": send_sd,
        }

    def _log_progress(self, start_time: float, saved_milestone: bool) -> None:
        recent_wr = (
            sum(self._recent_wins) / len(self._recent_wins)
            if self._recent_wins
            else 0.0
        )
        total_wr = self.total_wins / max(1, self.episodes_finished)
        elapsed = time.monotonic() - start_time
        if self.opponent == "selfplay":
            anchor_wr_str = (
                f"{(sum(self._anchor_wins) / len(self._anchor_wins)) * 100:.1f}%"
                if self._anchor_wins
                else "n/a"
            )
            pool_wr_str = (
                f"{(sum(self._pool_wins) / len(self._pool_wins)) * 100:.1f}%"
                if self._pool_wins
                else "n/a"
            )
            selfplay_metrics = (
                f"anchor_wr={anchor_wr_str} | "
                f"pool_wr={pool_wr_str} | "
            )
        else:
            selfplay_metrics = ""
        kl_ref_metric = (
            f"kl_ref={self.last_metrics.get('kl_ref', 0.0):.4f} | "
            if (
                self.trainer.config.kl_ref_coef > 0.0
                or self.last_metrics.get("kl_ref", 0.0) > 0.0
            )
            else ""
        )
        ent_c_metric = (
            f"ent_c={self.trainer.config.entropy_coef:.4f} | "
            if self.entropy_end is not None
            else ""
        )
        pbrs_metric = (
            f"pbrs={self.current_pbrs_scale:.2f} | "
            if (self.opponent == "selfplay" or self.pbrs_start != self.pbrs_end)
            else ""
        )
        aux_metric = (
            f"aux_loss={self.last_metrics.get('aux_loss', 0.0):.4f} | "
            if (
                self.trainer.config.aux_loss_coef > 0.0
                or self.last_metrics.get("aux_loss", 0.0) > 0.0
            )
            else ""
        )
        print(
            f"Episode {self.episodes_finished}/{self.total_episodes} | "
            f"{selfplay_metrics}"
            f"recent_wr={recent_wr * 100:.1f}% | "
            f"total_wr={total_wr * 100:.1f}% | "
            f"policy_loss={self.last_metrics['policy_loss']:.4f} | "
            f"value_loss={self.last_metrics['value_loss']:.4f} | "
            f"entropy={self.last_metrics['entropy']:.4f} | "
            f"{kl_ref_metric}"
            f"{aux_metric}"
            f"{ent_c_metric}"
            f"{pbrs_metric}"
            f"lr={self.current_lr:.2e} | "
            f"updates={self.updates_completed} | "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        if saved_milestone:
            print(f"Saved periodic checkpoint to {self.save_path}.", flush=True)

    @staticmethod
    def _shutdown_workers(workers: list[_WorkerHandle]) -> None:
        for w in workers:
            if w.proc.is_alive():
                try:
                    w.cmd_conn.send(("stop", None))
                except Exception:
                    pass
        for w in workers:
            if w.proc.is_alive():
                w.proc.join(timeout=2.0)
            if w.proc.is_alive():
                w.proc.terminate()
                w.proc.join(timeout=2.0)
            for conn in (w.cmd_conn, w.res_conn):
                try:
                    conn.close()
                except Exception:
                    pass

    def run(self) -> dict[str, Any]:
        """Run multi-shard parallel rollouts and centralized PPO updates until completion."""
        ctx = mp.get_context("spawn")
        model_spec = extract_model_spec(self.trainer.model)
        cpu_state_dict = clone_state_dict_cpu(self.trainer.model.state_dict())
        workers: list[_WorkerHandle] = []

        start_time = time.monotonic()
        next_snapshot_ep = self.snapshot_every
        next_save_ep = self.save_every if self.save_every > 0 else self.total_episodes + 1
        next_log_ep = self.log_interval

        try:
            for worker_id, port in enumerate(self.ports):
                parent_cmd, child_cmd = ctx.Pipe()
                parent_res, child_res = ctx.Pipe()
                worker_cfg = {
                    "model_spec": model_spec,
                    "initial_state_dict": cpu_state_dict,
                    "policy_version": self.policy_version,
                    "opponent_mode": self.opponent,
                    "max_concurrent": self.max_concurrent,
                    "battle_format": self.battle_format,
                    "selfplay_deterministic": self.selfplay_deterministic,
                    "shaping_weight": self.trainer.config.shaping_weight,
                    "pbrs_mode": self.trainer.config.pbrs_mode,
                }
                proc = ctx.Process(
                    target=self.worker_target,
                    args=(worker_id, port, child_cmd, child_res, worker_cfg),
                    daemon=True,
                )
                proc.start()
                child_cmd.close()
                child_res.close()
                workers.append(
                    _WorkerHandle(
                        worker_id=worker_id,
                        port=port,
                        proc=proc,
                        cmd_conn=parent_cmd,
                        res_conn=parent_res,
                        last_sent_version=self.policy_version,
                    )
                )

            # Wait for all workers to report ready
            pending_ready = {w.res_conn: w for w in workers}
            while pending_ready:
                ready_conns = wait(list(pending_ready.keys()), timeout=1.0)
                if not ready_conns:
                    for w in pending_ready.values():
                        if not w.proc.is_alive():
                            raise RuntimeError(
                                f"Worker {w.worker_id} (port {w.port}) exited before ready "
                                f"(exitcode={w.proc.exitcode})."
                            )
                    continue
                for conn in ready_conns:
                    w = pending_ready.pop(conn)
                    msg_type, msg_val = conn.recv()
                    if msg_type == "error":
                        raise RuntimeError(
                            f"Worker {w.worker_id} (port {w.port}) failed on startup:\n{msg_val}"
                        )
                    if msg_type != "ready":
                        raise RuntimeError(
                            f"Unexpected startup message from worker {w.worker_id}: {msg_type!r}"
                        )

            # Initial chunk dispatch
            for w in workers:
                if self.episodes_dispatched < self.total_episodes:
                    assignment = self._next_chunk_assignment(cpu_state_dict, w)
                    w.cmd_conn.send(("run_chunk", assignment))
                    w.busy = True

            # Aggregation + PPO update loop
            conn_to_worker = {w.res_conn: w for w in workers}
            while self.episodes_finished < self.total_episodes:
                busy_conns = [w.res_conn for w in workers if w.busy]
                if not busy_conns:
                    break
                ready_conns = wait(busy_conns, timeout=1.0)
                if not ready_conns:
                    for w in workers:
                        if w.busy and not w.proc.is_alive():
                            raise RuntimeError(
                                f"Worker {w.worker_id} (port {w.port}) died unexpectedly "
                                f"(exitcode={w.proc.exitcode})."
                            )
                    continue

                for conn in ready_conns:
                    w = conn_to_worker[conn]
                    w.busy = False
                    msg_type, result = conn.recv()
                    if msg_type == "error":
                        raise RuntimeError(
                            f"Worker {w.worker_id} (port {w.port}) raised error:\n{result}"
                        )
                    if msg_type != "chunk_done":
                        raise RuntimeError(
                            f"Unexpected worker message {msg_type!r} from worker {w.worker_id}"
                        )

                    episodes: list[EpisodePayload] = result["episodes"]
                    wins = int(result["wins"])
                    games = int(result["games"])
                    opp_kind = str(result["opp_kind"])
                    snap_tag = result["snap_tag"]

                    for ep in episodes:
                        append_episode_to_buffer(self.buffer, ep)

                    self.episodes_finished += games
                    self.total_wins += wins
                    for i in range(games):
                        win_flag = 1 if i < wins else 0
                        self._recent_wins.append(win_flag)
                        if opp_kind == "anchor":
                            self._anchor_wins.append(win_flag)
                        elif opp_kind == "pool":
                            self._pool_wins.append(win_flag)

                    if self.pool is not None and snap_tag is not None:
                        self.pool.record_chunk(snap_tag, wins, games)

                self.current_pbrs_scale = compute_linear_scale(
                    self.pbrs_start,
                    self.pbrs_end,
                    self.episodes_finished,
                    self.total_episodes,
                )

                if len(self.buffer) >= self.rollout_steps:
                    self._run_update()
                    cpu_state_dict = clone_state_dict_cpu(
                        self.trainer.model.state_dict()
                    )

                if self.pool is not None:
                    while (
                        self.episodes_finished >= next_snapshot_ep
                        and next_snapshot_ep < self.total_episodes
                    ):
                        new_tag = f"ep{self.episodes_finished}"
                        self.pool.add(cpu_state_dict, tag=new_tag)
                        print(
                            f"[Self-Play] Added snapshot '{new_tag}' to pool "
                            f"(size={len(self.pool)}/{self.pool_size}).",
                            flush=True,
                        )
                        next_snapshot_ep += self.snapshot_every

                saved_milestone = False
                if self.save_every > 0 and self.episodes_finished >= next_save_ep:
                    save_checkpoint(self.save_path, self.trainer.model)
                    atomic_backup_checkpoint(self.save_path, self.backup_dir)
                    if self.backup_dir is not None:
                        milestone_name = (
                            f"{self.save_path.stem}_ep{self.episodes_finished}"
                            f"{self.save_path.suffix}"
                        )
                        atomic_backup_checkpoint(
                            self.save_path,
                            self.backup_dir,
                            dest_name=milestone_name,
                        )
                    saved_milestone = True
                    while next_save_ep <= self.episodes_finished:
                        next_save_ep += self.save_every

                if (
                    self.episodes_finished >= next_log_ep
                    or saved_milestone
                    or self.episodes_finished >= self.total_episodes
                ):
                    self._log_progress(start_time, saved_milestone)
                    while next_log_ep <= self.episodes_finished:
                        next_log_ep += self.log_interval

                for w in workers:
                    if not w.busy and self.episodes_dispatched < self.total_episodes:
                        assignment = self._next_chunk_assignment(cpu_state_dict, w)
                        w.cmd_conn.send(("run_chunk", assignment))
                        w.busy = True

        except KeyboardInterrupt:
            if len(self.buffer) > 0:
                self._run_update()
            save_checkpoint(self.save_path, self.trainer.model)
            atomic_backup_checkpoint(self.save_path, self.backup_dir)
            print(
                f"\nTraining interrupted at {self.episodes_finished}/{self.total_episodes} episodes. "
                f"Saved checkpoint to {self.save_path}.",
                flush=True,
            )
            return {
                "interrupted": True,
                "episodes_finished": self.episodes_finished,
                "total_wins": self.total_wins,
                "updates_completed": self.updates_completed,
            }
        finally:
            self._shutdown_workers(workers)

        if len(self.buffer) > 0:
            final_metrics = self._run_update()
            print(
                f"Final flush update | "
                f"policy_loss={final_metrics['policy_loss']:.4f} | "
                f"value_loss={final_metrics['value_loss']:.4f} | "
                f"entropy={final_metrics['entropy']:.4f} | "
                f"updates={self.updates_completed}",
                flush=True,
            )

        save_checkpoint(self.save_path, self.trainer.model)
        atomic_backup_checkpoint(self.save_path, self.backup_dir)
        print(
            f"Training complete: {self.total_wins}/{self.episodes_finished} wins "
            f"({(self.total_wins / max(1, self.episodes_finished)) * 100:.1f}%). "
            f"Saved checkpoint to {self.save_path}.",
            flush=True,
        )
        return {
            "interrupted": False,
            "episodes_finished": self.episodes_finished,
            "total_wins": self.total_wins,
            "updates_completed": self.updates_completed,
        }
