"""Live Pokémon Showdown client for playing on play.pokemonshowdown.com."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from poke_env import AccountConfiguration, ShowdownServerConfiguration
from poke_env.battle import AbstractBattle
from poke_env.player import RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_agent import NNHarnessPlayer

logger = logging.getLogger(__name__)

DEFAULT_BATTLE_FORMAT = "gen1randombattle"
DEFAULT_LOG_OUT = "data/live_battles.jsonl"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")


def normalize_username(raw: str) -> str:
    """Normalize a Pokémon Showdown username to lowercase alphanumeric ID form."""
    return _NON_ALNUM_RE.sub("", raw.strip().lower())


def parse_allow_users(raw: str | None) -> list[str] | None:
    """Parse a comma-separated list of authorized Showdown usernames."""
    if raw is None or not raw.strip():
        return None
    users: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        norm = normalize_username(part)
        if norm and norm not in seen:
            seen.add(norm)
            users.append(norm)
    return users or None


def is_user_allowed(username: str, allow_users: Sequence[str] | None) -> bool:
    """Return True if ``allow_users`` is None/empty or contains ``username`` (normalized)."""
    if not allow_users:
        return True
    norm_user = normalize_username(username)
    allowed_set = {normalize_username(u) for u in allow_users if u and normalize_username(u)}
    if not allowed_set:
        return True
    return norm_user in allowed_set


def verify_env_gitignored(repo_root: Path | None = None) -> bool:
    """Check that ``.env`` is listed in ``.gitignore`` and warn if it is missing."""
    root = repo_root if repo_root is not None else _REPO_ROOT
    gitignore_path = root / ".gitignore"
    if not gitignore_path.is_file():
        logger.warning(".gitignore not found at %s; ensure .env is never committed.", gitignore_path)
        return False

    entries = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    covered = any(entry in {".env", "/.env", ".env*"} for entry in entries)
    if not covered:
        logger.warning(
            ".env is not covered by %s; add '.env' to .gitignore to protect credentials.",
            gitignore_path,
        )
    return covered


def load_credentials(
    *,
    env_path: Path | str | None = None,
    load_env_file: bool = True,
) -> AccountConfiguration:
    """Load and validate Showdown credentials from environment variables or ``.env``."""
    if load_env_file:
        dotenv_target = env_path if env_path is not None else (_REPO_ROOT / ".env")
        if Path(dotenv_target).is_file():
            load_dotenv(dotenv_path=dotenv_target, override=False)
        else:
            load_dotenv(override=False)

    username = os.environ.get("SHOWDOWN_USERNAME", "").strip()
    password = os.environ.get("SHOWDOWN_PASSWORD", "").strip()
    if not username or not password:
        raise ValueError(
            "SHOWDOWN_USERNAME and SHOWDOWN_PASSWORD must be set in the environment or .env file."
        )
    return AccountConfiguration(username, password)


def build_replay_url(battle_tag: str) -> str:
    """Build the public Pokémon Showdown replay URL from a battle tag."""
    slug = battle_tag.strip().removeprefix("battle-")
    return f"https://replay.pokemonshowdown.com/{slug}"


def determine_battle_result(battle: Any) -> str:
    """Return ``'win'``, ``'loss'``, or ``'tie'`` from a finished battle object."""
    won = getattr(battle, "won", None)
    if won is True:
        return "win"
    if won is False:
        return "loss"
    return "tie"


def build_battle_log_record(
    *,
    battle: Any,
    mode: str,
    agent: str,
    latencies_ms: Sequence[float],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Serialize one finished battle into the live JSONL telemetry record schema."""
    battle_tag = str(getattr(battle, "battle_tag", "") or "unknown")
    team = getattr(battle, "team", None) or {}
    remaining_pokemon = sum(1 for mon in team.values() if not bool(getattr(mon, "fainted", False)))
    avg_latency_ms = (
        round(float(sum(latencies_ms) / len(latencies_ms)), 3)
        if latencies_ms
        else 0.0
    )
    rating_raw = getattr(battle, "rating", None)
    ladder_rating = int(rating_raw) if isinstance(rating_raw, (int, float)) else None
    ts = timestamp or datetime.now(timezone.utc).isoformat()

    return {
        "timestamp": ts,
        "mode": mode,
        "agent": agent,
        "battle_tag": battle_tag,
        "replay_url": build_replay_url(battle_tag),
        "opponent": getattr(battle, "opponent_username", None) or "unknown",
        "result": determine_battle_result(battle),
        "turns": int(getattr(battle, "turn", 0) or 0),
        "remaining_pokemon": int(remaining_pokemon),
        "avg_latency_ms": avg_latency_ms,
        "ladder_rating": ladder_rating,
    }


def append_battle_log(log_path: str | Path, record: dict[str, Any]) -> None:
    """Append a single JSONL record to ``log_path``, creating parent directories if needed."""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


class _LiveTrackingMixin:
    """Mixin tracking turn latencies, allow-listed challenges, and JSONL battle records."""

    def __init__(
        self,
        *args: Any,
        live_mode: str,
        agent_spec: str,
        allow_users: Sequence[str] | None = None,
        log_out: str | Path | None = DEFAULT_LOG_OUT,
        defer_log_flush: bool = False,
        **kwargs: Any,
    ) -> None:
        self._live_mode = live_mode
        self._agent_spec = agent_spec
        self._allow_users: list[str] | None = (
            [normalize_username(u) for u in allow_users if normalize_username(u)]
            if allow_users
            else None
        )
        self._log_out: Path | None = Path(log_out) if log_out else None
        self._defer_log_flush = bool(defer_log_flush)
        self._battle_latencies: dict[str, list[float]] = defaultdict(list)
        self._pending_finished_battles: dict[str, AbstractBattle] = {}
        self._logged_battle_tags: set[str] = set()
        self.completed_records: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)

    async def _handle_challenge_request(self, split_message: list[str]) -> None:
        """Filter incoming challenges by ``--allow-users`` when configured."""
        challenger = split_message[2].strip() if len(split_message) > 2 else ""
        if challenger and not is_user_allowed(challenger, self._allow_users):
            logger.info("Ignoring challenge from unauthorized user '%s'.", challenger)
            return
        await super()._handle_challenge_request(split_message)  # type: ignore[misc]

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Measure decision latency while delegating move selection to the underlying player."""
        start = time.perf_counter()
        order = super().choose_move(battle)  # type: ignore[misc]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        battle_tag = getattr(battle, "battle_tag", None)
        if battle_tag:
            self._battle_latencies[str(battle_tag)].append(elapsed_ms)
        return order

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        """Queue finished battle for JSONL logging and emit immediately unless deferred."""
        try:
            super()._battle_finished_callback(battle)  # type: ignore[misc]
        finally:
            battle_tag = str(getattr(battle, "battle_tag", "") or "")
            if battle_tag and battle_tag not in self._logged_battle_tags:
                self._pending_finished_battles[battle_tag] = battle
                if not self._defer_log_flush:
                    self.flush_finished_battles()

    def flush_finished_battles(self) -> list[dict[str, Any]]:
        """Serialize and append any pending finished battles cleanly (deduplicated)."""
        written: list[dict[str, Any]] = []
        for battle_tag in list(self._pending_finished_battles.keys()):
            battle = self._pending_finished_battles.pop(battle_tag)
            if battle_tag in self._logged_battle_tags:
                continue
            latencies = self._battle_latencies.pop(battle_tag, [])
            record = build_battle_log_record(
                battle=battle,
                mode=self._live_mode,
                agent=self._agent_spec,
                latencies_ms=latencies,
            )
            if self._log_out is not None:
                append_battle_log(self._log_out, record)
            self._logged_battle_tags.add(battle_tag)
            self.completed_records.append(record)
            written.append(record)
        return written


class LiveNNPlayer(_LiveTrackingMixin, NNHarnessPlayer):
    """Live Showdown player backed by an ``NNHarnessPlayer`` checkpoint."""


class LiveHeuristicPlayer(_LiveTrackingMixin, SimpleHeuristicsPlayer):
    """Live Showdown player backed by ``SimpleHeuristicsPlayer``."""


class LiveRandomPlayer(_LiveTrackingMixin, RandomPlayer):
    """Live Showdown player backed by ``RandomPlayer``."""


def build_live_player(
    *,
    agent_spec: str,
    account_configuration: AccountConfiguration,
    battle_format: str = DEFAULT_BATTLE_FORMAT,
    mode: str = "challenge",
    allow_users: Sequence[str] | None = None,
    timer: bool = True,
    log_out: str | Path | None = DEFAULT_LOG_OUT,
    device: str = "cpu",
    start_listening: bool = True,
    defer_log_flush: bool = True,
) -> LiveNNPlayer | LiveHeuristicPlayer | LiveRandomPlayer:
    """Instantiate a live Pokémon Showdown player connected to ``ShowdownServerConfiguration``."""
    spec = agent_spec.strip()
    common_kwargs: dict[str, Any] = {
        "live_mode": mode,
        "agent_spec": spec,
        "allow_users": allow_users,
        "log_out": log_out,
        "defer_log_flush": defer_log_flush,
        "account_configuration": account_configuration,
        "battle_format": battle_format,
        "server_configuration": ShowdownServerConfiguration,
        "max_concurrent_battles": 1,
        "start_timer_on_battle_start": bool(timer),
        "start_listening": start_listening,
    }

    if spec == "heuristic":
        return LiveHeuristicPlayer(**common_kwargs)
    if spec == "random":
        return LiveRandomPlayer(**common_kwargs)
    if spec.startswith("nn:"):
        ckpt_path = spec.removeprefix("nn:").strip()
        if not ckpt_path:
            raise ValueError(f"Invalid neural network specifier '{spec}': expected 'nn:<path>'.")
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return LiveNNPlayer(
            agent_name=f"nn:{Path(ckpt_path).name}",
            metrics_store=None,
            checkpoint_path=ckpt_path,
            deterministic=True,
            device=device,
            **common_kwargs,
        )

    raise ValueError(
        f"Unsupported agent '{agent_spec}'. Use 'nn:<path>', 'heuristic', or 'random'."
    )


async def cleanup_player(player: Any) -> None:
    """Flush pending battle logs and close any open Showdown websocket/resources."""
    if player is None:
        return
    try:
        flush_fn = getattr(player, "flush_finished_battles", None)
        if callable(flush_fn):
            flush_fn()
    except Exception as exc:
        logger.debug("Error flushing battle logs during cleanup: %s", exc)

    ps_client = getattr(player, "ps_client", None)
    if ps_client is not None and getattr(ps_client, "websocket", None) is not None:
        try:
            await asyncio.wait_for(ps_client.stop_listening(), timeout=5.0)
        except Exception as exc:
            logger.debug("Error stopping Showdown listener: %s", exc)

    close_fn = getattr(player, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:
            logger.debug("Error closing player: %s", exc)


async def run_live_session(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run the live Showdown loop in ``challenge`` or ``ladder`` mode with clean shutdown."""
    verify_env_gitignored()
    account_config = load_credentials()
    allow_users = parse_allow_users(args.allow_users)

    completed_records: list[dict[str, Any]] = []
    target_games = int(args.games)
    consecutive_errors = 0
    max_retries = max(0, int(args.max_retries))
    player: LiveNNPlayer | LiveHeuristicPlayer | LiveRandomPlayer | None = None

    try:
        while target_games == 0 or len(completed_records) < target_games:
            try:
                if player is None:
                    player = build_live_player(
                        agent_spec=args.agent,
                        account_configuration=account_config,
                        battle_format=args.battle_format,
                        mode=args.mode,
                        allow_users=allow_users,
                        timer=args.timer,
                        log_out=args.log_out,
                        device=args.device,
                        start_listening=True,
                        defer_log_flush=True,
                    )
                    if args.mode == "challenge":
                        allowed_desc = ", ".join(allow_users) if allow_users else "anyone"
                        goal_desc = "unlimited" if target_games == 0 else str(target_games)
                        print(
                            f"[challenge] Connected as {account_config.username} "
                            f"({args.battle_format}); waiting for challenges from [{allowed_desc}] "
                            f"(target={goal_desc}, timer={'on' if args.timer else 'off'})."
                        )
                    else:
                        print(
                            f"[ladder] Connected as {account_config.username} "
                            f"({args.battle_format}); playing {target_games} ladder game(s) "
                            f"(cooldown={args.cooldown:.1f}s, timer={'on' if args.timer else 'off'})."
                        )

                if args.mode == "challenge":
                    await player.accept_challenges(allow_users, 1)
                else:
                    await player.ladder(1)

                # Allow trailing |raw| rating packets on ladder a brief moment to settle.
                await asyncio.sleep(0.2)
                new_records = player.flush_finished_battles()
                completed_records.extend(new_records)
                consecutive_errors = 0

                for rec in new_records:
                    rating_part = (
                        f" | rating={rec['ladder_rating']}"
                        if rec["ladder_rating"] is not None
                        else ""
                    )
                    print(
                        f"[{rec['mode']}] {rec['result'].upper()} vs {rec['opponent']} "
                        f"in {rec['turns']} turns (rem={rec['remaining_pokemon']}, "
                        f"lat={rec['avg_latency_ms']:.2f}ms{rating_part}) -> {rec['replay_url']}"
                    )

                if (
                    args.mode == "ladder"
                    and args.cooldown > 0
                    and (target_games == 0 or len(completed_records) < target_games)
                ):
                    await asyncio.sleep(args.cooldown)

            except (asyncio.CancelledError, KeyboardInterrupt):
                raise
            except Exception as exc:
                consecutive_errors += 1
                logger.warning(
                    "Live Showdown connection/session error (%d/%d): %s: %s",
                    consecutive_errors,
                    max_retries + 1,
                    type(exc).__name__,
                    exc,
                )
                if player is not None:
                    completed_records.extend(player.flush_finished_battles())
                await cleanup_player(player)
                player = None
                if consecutive_errors > max_retries:
                    raise
                if args.reconnect_wait > 0:
                    await asyncio.sleep(args.reconnect_wait)
    finally:
        if player is not None:
            remaining = player.flush_finished_battles()
            completed_records.extend(remaining)
            await cleanup_player(player)

    return completed_records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live Pokémon Showdown play."""
    parser = argparse.ArgumentParser(
        description="Connect a poke-showdown-harness agent to play.pokemonshowdown.com."
    )
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="Agent specifier: 'nn:<checkpoint_path>', 'heuristic', or 'random'.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["challenge", "ladder"],
        default="challenge",
        help="Play mode: 'challenge' (accept incoming challenges) or 'ladder' (auto-queue).",
    )
    parser.add_argument(
        "--battle-format",
        type=str,
        default=DEFAULT_BATTLE_FORMAT,
        help=f"Showdown battle format (default: {DEFAULT_BATTLE_FORMAT}).",
    )
    parser.add_argument(
        "--allow-users",
        type=str,
        default=None,
        help="Comma-separated list of usernames permitted to challenge in challenge mode.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help=(
            "Number of games to play (default: 5 in ladder mode, 0 = continuous in challenge mode)."
        ),
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=8.0,
        help="Cooldown seconds between ladder matches (default: 8.0).",
    )
    parser.add_argument(
        "--timer",
        dest="timer",
        action="store_true",
        default=True,
        help="Enable battle timer when a game starts (default: enabled).",
    )
    parser.add_argument(
        "--no-timer",
        dest="timer",
        action="store_false",
        help="Disable automatic /timer on when a battle starts.",
    )
    parser.add_argument(
        "--log-out",
        type=str,
        default=DEFAULT_LOG_OUT,
        help=f"JSONL output path for completed battles (default: {DEFAULT_LOG_OUT}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device for neural agents (default: cpu).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum consecutive reconnect attempts after network failures (default: 3).",
    )
    parser.add_argument(
        "--reconnect-wait",
        type=float,
        default=10.0,
        help="Seconds to wait before reconnecting after a network error (default: 10.0).",
    )

    args = parser.parse_args(argv)
    if args.games is None:
        args.games = 5 if args.mode == "ladder" else 0
    if args.games < 0:
        parser.error("--games must be >= 0.")
    if args.cooldown < 0:
        parser.error("--cooldown must be >= 0.")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0.")
    if args.reconnect_wait < 0:
        parser.error("--reconnect-wait must be >= 0.")
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for live Pokémon Showdown execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args(argv)
    try:
        records = asyncio.run(run_live_session(args))
        print(
            f"Session finished cleanly: {len(records)} battle(s) logged to {args.log_out}."
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user; exiting cleanly.", file=sys.stderr)


if __name__ == "__main__":
    main()
