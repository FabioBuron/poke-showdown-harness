"""CLI training script for pure-PyTorch PPO with Gen 1 PBRS reward shaping."""

from __future__ import annotations

import argparse
import asyncio
import os
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import AbstractBattle, Pokemon
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import ActorCriticNet, load_checkpoint, save_checkpoint
from poke_harness.core.actions import action_index_to_order, get_action_mask
from poke_harness.core.features import encode_battle_state
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    extract_battle_state,
)
from poke_harness.training.ppo import (
    PPOConfig,
    PPOTrainer,
    RolloutBuffer,
    compute_turn_reward,
)

DEFAULT_BATTLE_FORMAT = "gen1randombattle"

PendingTransition = tuple[
    np.ndarray,
    np.ndarray,
    int,
    float,
    float,
    BattleState,
]


def _parse_hidden_sizes(raw: str) -> tuple[int, ...]:
    """Parse comma-separated positive integer layer widths."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--hidden-sizes must specify at least one integer layer width")
    sizes = tuple(int(part) for part in parts)
    if any(size <= 0 for size in sizes):
        raise ValueError("--hidden-sizes entries must all be positive integers")
    return sizes


def _empty_active_pokemon() -> ActivePokemonState:
    """Return a zeroed ActivePokemonState fallback when active_pokemon is None."""
    return ActivePokemonState(
        species="unknown",
        hp_fraction=0.0,
        types=[],
        status=None,
        boosts={},
        base_speed=0,
    )


def _pokemon_to_bench_state(pokemon: Pokemon) -> BenchPokemonState:
    """Convert a poke-env Pokemon into a minimal BenchPokemonState for terminal PBRS."""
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


def _extract_final_battle_state(battle: AbstractBattle) -> BattleState:
    """Extract BattleState at battle end, handling None active Pokemon gracefully."""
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


class PPOTrainingPlayer(Player):
    """poke-env Player that collects on-policy PBRS transitions and trains via PPO."""

    def __init__(
        self,
        trainer: PPOTrainer,
        buffer: RolloutBuffer,
        rollout_steps: int,
        total_episodes: int,
        log_interval: int = 10,
        save_path: str | Path | None = None,
        save_every: int = 50,
        **kwargs: Any,
    ) -> None:
        self.trainer = trainer
        self.buffer = buffer
        self.rollout_steps = rollout_steps
        self.total_episodes = total_episodes
        self.log_interval = max(1, log_interval)
        self.save_path = Path(save_path) if save_path is not None else None
        self.save_every = save_every
        self._pending: dict[str, PendingTransition] = {}
        self.episodes_finished = 0
        self.updates_completed = 0
        self.total_wins: int = 0
        self._recent_wins: deque[int] = deque(maxlen=50)
        self.last_metrics: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "total_loss": 0.0,
        }
        super().__init__(**kwargs)

    def _run_update(self, last_value: float) -> dict[str, float]:
        metrics = self.trainer.update(self.buffer, last_value=last_value)
        self.buffer.clear()
        self.last_metrics = metrics
        self.updates_completed += 1
        return metrics

    def _estimate_value(self, obs: np.ndarray) -> float:
        self.trainer.model.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.trainer.device
            ).unsqueeze(0)
            _, value_t = self.trainer.model(obs_t)
        return float(value_t.item())

    def flush(self) -> dict[str, float] | None:
        """Train on any remaining buffered transitions at the end of training."""
        if len(self.buffer) == 0:
            return None
        return self._run_update(last_value=0.0)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        curr_state = extract_battle_state(battle)
        obs = encode_battle_state(curr_state)
        mask = np.asarray(get_action_mask(battle), dtype=bool)
        shaping_weight = self.trainer.config.shaping_weight

        if not mask.any():
            pending = self._pending.pop(battle.battle_tag, None)
            if pending is not None:
                prev_obs, prev_mask, prev_action, prev_log_prob, prev_value, prev_state = pending
                reward = compute_turn_reward(
                    prev_state,
                    curr_state,
                    battle_finished=False,
                    won=None,
                    shaping_weight=shaping_weight,
                )
                self.buffer.add(
                    prev_obs,
                    prev_mask,
                    prev_action,
                    prev_log_prob,
                    reward,
                    prev_value,
                    False,
                )
                if len(self.buffer) >= self.rollout_steps:
                    bootstrap_value = self._estimate_value(obs)
                    self._run_update(last_value=bootstrap_value)
            return self.choose_random_move(battle)

        self.trainer.model.eval()
        with torch.no_grad():
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=self.trainer.device
            ).unsqueeze(0)
            mask_t = torch.as_tensor(
                mask, dtype=torch.bool, device=self.trainer.device
            ).unsqueeze(0)
            action_t, log_prob_t, value_t = self.trainer.model.act(
                obs_t, mask_t, deterministic=False
            )

        action_idx = int(action_t.item())
        log_prob = float(log_prob_t.item())
        value = float(value_t.item())

        pending = self._pending.pop(battle.battle_tag, None)
        if pending is not None:
            prev_obs, prev_mask, prev_action, prev_log_prob, prev_value, prev_state = pending
            reward = compute_turn_reward(
                prev_state,
                curr_state,
                battle_finished=False,
                won=None,
                shaping_weight=shaping_weight,
            )
            self.buffer.add(
                prev_obs,
                prev_mask,
                prev_action,
                prev_log_prob,
                reward,
                prev_value,
                False,
            )
            if len(self.buffer) >= self.rollout_steps:
                self._run_update(last_value=value)

        self._pending[battle.battle_tag] = (
            obs,
            mask,
            action_idx,
            log_prob,
            value,
            curr_state,
        )
        return action_index_to_order(battle, action_idx)

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        super()._battle_finished_callback(battle)
        self.episodes_finished += 1
        won = battle.won is True
        self._recent_wins.append(1 if won else 0)
        if won:
            self.total_wins += 1

        pending = self._pending.pop(battle.battle_tag, None)
        if pending is not None:
            prev_obs, prev_mask, prev_action, prev_log_prob, prev_value, prev_state = pending
            final_state = _extract_final_battle_state(battle)
            reward = compute_turn_reward(
                prev_state,
                final_state,
                battle_finished=True,
                won=battle.won,
                shaping_weight=self.trainer.config.shaping_weight,
            )
            self.buffer.add(
                prev_obs,
                prev_mask,
                prev_action,
                prev_log_prob,
                reward,
                prev_value,
                True,
            )
            if len(self.buffer) >= self.rollout_steps:
                self._run_update(last_value=0.0)

        saved_milestone = (
            self.save_every > 0
            and self.save_path is not None
            and self.episodes_finished % self.save_every == 0
        )
        if saved_milestone:
            save_checkpoint(self.save_path, self.trainer.model)

        is_save_step = self.save_every > 0 and self.episodes_finished % self.save_every == 0
        if (
            self.episodes_finished % self.log_interval == 0
            or is_save_step
            or self.episodes_finished == self.total_episodes
        ):
            recent_wr = (
                sum(self._recent_wins) / len(self._recent_wins)
                if self._recent_wins
                else 0.0
            )
            total_wr = self.total_wins / self.episodes_finished
            print(
                f"Episode {self.episodes_finished}/{self.total_episodes} | "
                f"recent_wr={recent_wr * 100:.1f}% | "
                f"total_wr={total_wr * 100:.1f}% | "
                f"policy_loss={self.last_metrics['policy_loss']:.4f} | "
                f"value_loss={self.last_metrics['value_loss']:.4f} | "
                f"entropy={self.last_metrics['entropy']:.4f} | "
                f"updates={self.updates_completed}",
                flush=True,
            )
            if saved_milestone:
                print(f"Saved periodic checkpoint to {self.save_path}.", flush=True)


def build_unique_accounts() -> tuple[AccountConfiguration, AccountConfiguration]:
    """Generate unique Showdown trainer and opponent account configurations."""
    tag = uuid.uuid4().hex[:8]
    return (
        AccountConfiguration(f"Tr{tag}", None),
        AccountConfiguration(f"Op{tag}", None),
    )


def build_or_load_model(
    hidden_sizes: tuple[int, ...],
    init_from: str | Path | None = None,
    device: str = "cpu",
) -> ActorCriticNet:
    """Create a fresh ActorCriticNet or resume from an existing checkpoint."""
    if init_from is not None:
        model = load_checkpoint(init_from, device=device)
        model.train()
        print(
            f"Loaded checkpoint from {init_from} "
            f"(input_dim={model.input_dim}, hidden_sizes={model.hidden_sizes}, "
            f"action_dim={model.action_dim}).",
            flush=True,
        )
        return model
    return ActorCriticNet(hidden_sizes=hidden_sizes)


def build_opponent(
    name: str,
    *,
    battle_format: str,
    server_configuration: ServerConfiguration,
    **kwargs: Any,
) -> Player:
    """Instantiate a poke-env opponent player."""
    if name == "random":
        return RandomPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if name == "heuristic":
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    raise ValueError(f"Unsupported opponent '{name}'. Expected 'random' or 'heuristic'.")


async def run_training(args: argparse.Namespace) -> None:
    """Run online PPO training against the selected Showdown opponent."""
    hidden_sizes = _parse_hidden_sizes(args.hidden_sizes)
    model = build_or_load_model(hidden_sizes, init_from=args.init_from, device="cpu")
    config = PPOConfig(shaping_weight=args.shaping_weight)
    trainer = PPOTrainer(model=model, config=config, device="cpu")
    buffer = RolloutBuffer()

    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{args.port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
    trainer_account, opponent_account = build_unique_accounts()
    opponent = build_opponent(
        args.opponent,
        battle_format=DEFAULT_BATTLE_FORMAT,
        server_configuration=server_config,
        account_configuration=opponent_account,
    )
    log_interval = 1 if args.episodes <= 10 else 10
    player = PPOTrainingPlayer(
        trainer=trainer,
        buffer=buffer,
        rollout_steps=args.rollout_steps,
        total_episodes=args.episodes,
        log_interval=log_interval,
        save_path=args.save_path,
        save_every=args.save_every,
        battle_format=DEFAULT_BATTLE_FORMAT,
        server_configuration=server_config,
        account_configuration=trainer_account,
    )

    try:
        await player.battle_against(opponent, n_battles=args.episodes)
    except (KeyboardInterrupt, asyncio.CancelledError):
        player.flush()
        save_checkpoint(args.save_path, model)
        print(
            f"\nTraining interrupted at {player.episodes_finished}/{args.episodes} episodes. "
            f"Saved checkpoint to {args.save_path}.",
            flush=True,
        )
        return

    final_metrics = player.flush()
    if final_metrics is not None:
        print(
            f"Final flush update | "
            f"policy_loss={final_metrics['policy_loss']:.4f} | "
            f"value_loss={final_metrics['value_loss']:.4f} | "
            f"entropy={final_metrics['entropy']:.4f} | "
            f"updates={player.updates_completed}",
            flush=True,
        )

    save_checkpoint(args.save_path, model)
    print(
        f"Training complete: {player.n_won_battles}/{player.n_finished_battles} wins "
        f"({(player.n_won_battles / max(1, player.n_finished_battles)) * 100:.1f}%). "
        f"Saved checkpoint to {args.save_path}.",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for PPO training."""
    parser = argparse.ArgumentParser(
        description="Train an ActorCriticNet with PPO and Gen 1 PBRS on Pokémon Showdown."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of training battles to play (default: 50).",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        choices=("random", "heuristic"),
        default="heuristic",
        help="Opponent type ('random' or 'heuristic', default: 'heuristic').",
    )
    parser.add_argument(
        "--hidden-sizes",
        type=str,
        default="128,128",
        help="Comma-separated hidden layer sizes (default: '128,128').",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=512,
        help="Number of transitions per PPO rollout update (default: 512).",
    )
    parser.add_argument(
        "--shaping-weight",
        type=float,
        default=1.0,
        help="Multiplier for PBRS potential difference reward (default: 1.0).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="models/nn_ppo.pt",
        help="Destination path for saved PyTorch checkpoint (default: 'models/nn_ppo.pt').",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize weights and resume training from.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Save a periodic checkpoint every N episodes (0 disables periodic saves; default: 50).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SHOWDOWN_PORT", "8001"),
        help="Local Pokémon Showdown port (default: SHOWDOWN_PORT or 8001).",
    )
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be a positive integer.")
    if args.rollout_steps <= 0:
        parser.error("--rollout-steps must be a positive integer.")
    if args.save_every < 0:
        parser.error("--save-every must be a non-negative integer.")
    _parse_hidden_sizes(args.hidden_sizes)
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    load_dotenv()
    args = parse_args(argv)
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
