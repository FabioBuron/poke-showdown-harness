"""Pluggable CLI benchmark runner and DuckDB leaderboard for Pokémon Showdown agents."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ServerConfiguration,
)
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer

from poke_harness.agents.llm_agent import LLMHarnessPlayer
from poke_harness.agents.nn_agent import NNHarnessPlayer
from poke_harness.core.harness import HarnessPlayer, RandomHarnessPlayer
from poke_harness.core.storage import MetricsStore

DEFAULT_BATTLE_FORMAT = "gen1randombattle"


def _extract_nn_checkpoint_path(spec: str) -> str:
    """Extract and validate a checkpoint path from an ``nn:<path>`` specifier."""
    ckpt_path = spec.removeprefix("nn:").strip()
    if not ckpt_path:
        raise ValueError(
            f"Invalid neural network specifier '{spec}': expected 'nn:<path>'."
        )
    return ckpt_path


def canonical_opponent_name(name: str) -> str:
    """Return the canonical leaderboard opponent name for a CLI opponent specifier."""
    if name.startswith("nn:"):
        ckpt_path = _extract_nn_checkpoint_path(name)
        return f"nn:{Path(ckpt_path).name}"
    return name


def build_opponent(
    name: str,
    *,
    battle_format: str,
    server_configuration: ServerConfiguration,
    **kwargs: Any,
) -> Player:
    """Instantiate an opponent Player from a CLI identifier."""
    if name == "heuristic":
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if name == "random":
        return RandomPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if name.startswith("nn:"):
        ckpt_path = _extract_nn_checkpoint_path(name)
        return NNHarnessPlayer(
            agent_name=canonical_opponent_name(name),
            metrics_store=None,
            checkpoint_path=ckpt_path,
            deterministic=True,
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported opponent '{name}'. Supported options: 'heuristic', 'random', 'nn:<path>'."
    )


def build_agent(
    model: str,
    *,
    agent_name: str,
    metrics_store: MetricsStore,
    opponent_name: str,
    battle_format: str,
    server_configuration: ServerConfiguration,
    max_rpm: float | None = None,
    llm_api_retries: int = 6,
    **kwargs: Any,
) -> HarnessPlayer:
    """Instantiate a HarnessPlayer from a model string."""
    if model == "random":
        return RandomHarnessPlayer(
            agent_name=agent_name,
            metrics_store=metrics_store,
            opponent_name=opponent_name,
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    if model.startswith("nn:"):
        ckpt_path = _extract_nn_checkpoint_path(model)
        return NNHarnessPlayer(
            agent_name=agent_name,
            metrics_store=metrics_store,
            checkpoint_path=ckpt_path,
            deterministic=True,
            opponent_name=opponent_name,
            battle_format=battle_format,
            server_configuration=server_configuration,
            **kwargs,
        )
    return LLMHarnessPlayer(
        agent_name=agent_name,
        metrics_store=metrics_store,
        model_name=model,
        opponent_name=opponent_name,
        battle_format=battle_format,
        server_configuration=server_configuration,
        max_rpm=max_rpm,
        api_retry_attempts=llm_api_retries,
        max_rate_limit_retries=6,
        **kwargs,
    )


def format_leaderboard_table(rows: list[dict[str, Any]]) -> str:
    """Format DuckDB leaderboard rows into an aligned console table."""
    if not rows:
        return "No hay resultados registrados en DuckDB."

    headers = [
        "Agente",
        "Rival",
        "Victorias",
        "Win Rate",
        "Margen",
        "Latencia ms",
        "Tokens/turno",
        "Fallbacks",
    ]
    formatted_rows = [
        [
            str(row["agent_name"]),
            str(row["opponent_name"]),
            f"{row['wins']}/{row['total_battles']}",
            f"{row['win_rate'] * 100:.1f}%",
            f"{row['avg_remaining_diff']:+.2f}",
            f"{row['avg_latency_ms']:.1f}",
            f"{row['avg_tokens_per_turn']:.1f}",
            str(row["total_fallbacks"]),
        ]
        for row in rows
    ]

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in formatted_rows))
        for i in range(len(headers))
    ]
    right_aligned = {2, 3, 4, 5, 6, 7}

    def _format_row(cols: list[str]) -> str:
        cells = [
            cols[i].rjust(widths[i]) if i in right_aligned else cols[i].ljust(widths[i])
            for i in range(len(cols))
        ]
        return " | ".join(cells)

    header_line = _format_row(headers)
    separator_line = "-+-".join("-" * w for w in widths)
    body_lines = [_format_row(r) for r in formatted_rows]
    return "\n".join([header_line, separator_line, *body_lines])


async def run_benchmark(
    *,
    model: str,
    agent_name: str,
    opponent_name: str,
    games: int,
    db_path: str,
    port: str,
    battle_format: str = DEFAULT_BATTLE_FORMAT,
    llm_rpm: float | None = None,
    llm_api_retries: int = 6,
    max_concurrent: int = 1,
) -> list[dict[str, Any]]:
    """Run N battles against the chosen opponent and return leaderboard rows."""
    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )

    with MetricsStore(db_path) as store:
        opponent_label = canonical_opponent_name(opponent_name)
        tag = uuid.uuid4().hex[:8]
        agent_account = AccountConfiguration(f"Ag{tag}", None)
        opp_account = AccountConfiguration(f"Op{tag}", None)
        opponent = build_opponent(
            opponent_name,
            battle_format=battle_format,
            server_configuration=server_config,
            account_configuration=opp_account,
            max_concurrent_battles=max_concurrent,
        )
        agent = build_agent(
            model,
            agent_name=agent_name,
            metrics_store=store,
            opponent_name=opponent_label,
            battle_format=battle_format,
            server_configuration=server_config,
            account_configuration=agent_account,
            max_concurrent_battles=max_concurrent,
            max_rpm=llm_rpm,
            llm_api_retries=llm_api_retries,
        )
        try:
            await agent.battle_against(opponent, n_battles=games)
        finally:
            close_fn = getattr(agent, "close", None)
            if callable(close_fn):
                close_fn()

        if isinstance(agent, LLMHarnessPlayer) and agent.total_llm_turns > 0:
            stats = agent.get_usage_stats()
            print(
                f"LLM Cache Summary [{agent_name}]: "
                f"cached_tokens={stats['total_cached_tokens']}/{stats['total_input_tokens']} "
                f"({stats['cache_hit_ratio'] * 100:.1f}% hit ratio across "
                f"{stats['cache_hit_turns']}/{stats['total_llm_turns']} cached turns, "
                f"output_tokens={stats['total_output_tokens']}, "
                f"429_retries={stats['rate_limit_429_count']}, "
                f"429_fatal={stats['rate_limit_fatal_count']})"
            )

        if isinstance(opponent, HarnessPlayer) and opponent.total_turns_played > 0:
            opp_avg_lat = opponent.total_latency_ms / opponent.total_turns_played
            print(
                f"Opponent Telemetry [{opponent_label}]: "
                f"turns={opponent.total_turns_played}, "
                f"avg_latency_ms={opp_avg_lat:.2f}, "
                f"fallbacks={opponent.total_fallbacks_count}"
            )

        return store.get_leaderboard(opponent_name=opponent_label)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run Pokémon Showdown agent benchmarks and display the DuckDB leaderboard."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="PydanticAI model string (e.g. 'google-gla:gemini-2.5-flash'), 'random', or 'nn:<path>'.",
    )
    parser.add_argument(
        "--agent-name",
        type=str,
        default=None,
        help="Optional agent name stored in DuckDB (defaults to --model).",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default=None,
        help="Opponent to evaluate against ('heuristic', 'random', or 'nn:<path>').",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Number of battles to run (default: 10).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="data/benchmark.duckdb",
        help="DuckDB database path (default: data/benchmark.duckdb).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SHOWDOWN_PORT", "8001"),
        help="Local Pokémon Showdown port (default: SHOWDOWN_PORT or 8001).",
    )
    parser.add_argument(
        "--llm-rpm",
        type=float,
        default=None,
        help="Optional max requests per minute rate limit for LLM agents (default: unlimited).",
    )
    parser.add_argument(
        "--llm-api-retries",
        type=int,
        default=6,
        help="Retry attempts for transient non-429 LLM API errors (default: 6).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Maximum concurrent battles for agent and opponent (default: 1).",
    )
    parser.add_argument(
        "--leaderboard-only",
        action="store_true",
        help="Skip running battles and only print the current DuckDB leaderboard.",
    )

    args = parser.parse_args(argv)
    if args.llm_rpm is not None and args.llm_rpm <= 0:
        parser.error("--llm-rpm must be > 0.")
    if args.llm_api_retries < 0:
        parser.error("--llm-api-retries must be >= 0.")
    if args.max_concurrent < 1:
        parser.error("--max-concurrent must be >= 1.")
    if not args.leaderboard_only and not args.model:
        parser.error("--model is required unless --leaderboard-only is specified.")
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    load_dotenv()
    args = parse_args(argv)

    if args.leaderboard_only:
        leaderboard_opponent = (
            canonical_opponent_name(args.opponent)
            if args.opponent is not None
            else None
        )
        with MetricsStore(args.db) as store:
            rows = store.get_leaderboard(opponent_name=leaderboard_opponent)
        print(format_leaderboard_table(rows))
        return

    opponent_label = args.opponent or "heuristic"
    agent_name = args.agent_name or args.model

    rows = asyncio.run(
        run_benchmark(
            model=args.model,
            agent_name=agent_name,
            opponent_name=opponent_label,
            games=args.games,
            db_path=args.db,
            port=args.port,
            llm_rpm=args.llm_rpm,
            llm_api_retries=args.llm_api_retries,
            max_concurrent=args.max_concurrent,
        )
    )
    print(format_leaderboard_table(rows))


if __name__ == "__main__":
    main()
