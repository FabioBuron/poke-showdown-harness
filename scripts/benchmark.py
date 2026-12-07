"""Pluggable CLI benchmark runner and DuckDB leaderboard for Pokémon Showdown agents."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Any

from dotenv import load_dotenv
from poke_env import LocalhostServerConfiguration, ServerConfiguration
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer

from poke_harness.agents.llm_agent import LLMHarnessPlayer
from poke_harness.core.harness import HarnessPlayer, RandomHarnessPlayer
from poke_harness.core.storage import MetricsStore

DEFAULT_BATTLE_FORMAT = "gen1randombattle"


def build_opponent(
    name: str,
    *,
    battle_format: str,
    server_configuration: ServerConfiguration,
) -> Player:
    """Instantiate an opponent Player from a CLI identifier."""
    if name == "heuristic":
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
        )
    if name == "random":
        return RandomPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
        )
    if name.startswith("nn:"):
        raise NotImplementedError(
            "Neural network opponents ('nn:<path>') will be supported in Phase 3."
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
) -> HarnessPlayer:
    """Instantiate a HarnessPlayer from a model string."""
    if model == "random":
        return RandomHarnessPlayer(
            agent_name=agent_name,
            metrics_store=metrics_store,
            opponent_name=opponent_name,
            battle_format=battle_format,
            server_configuration=server_configuration,
        )
    return LLMHarnessPlayer(
        agent_name=agent_name,
        metrics_store=metrics_store,
        model_name=model,
        opponent_name=opponent_name,
        battle_format=battle_format,
        server_configuration=server_configuration,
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
) -> list[dict[str, Any]]:
    """Run N battles against the chosen opponent and return leaderboard rows."""
    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )

    with MetricsStore(db_path) as store:
        opponent = build_opponent(
            opponent_name,
            battle_format=battle_format,
            server_configuration=server_config,
        )
        agent = build_agent(
            model,
            agent_name=agent_name,
            metrics_store=store,
            opponent_name=opponent_name,
            battle_format=battle_format,
            server_configuration=server_config,
        )
        try:
            await agent.battle_against(opponent, n_battles=games)
        finally:
            close_fn = getattr(agent, "close", None)
            if callable(close_fn):
                close_fn()

        return store.get_leaderboard(opponent_name=opponent_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run Pokémon Showdown agent benchmarks and display the DuckDB leaderboard."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="PydanticAI model string (e.g. 'google-gla:gemini-2.5-flash') or 'random'.",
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
        "--leaderboard-only",
        action="store_true",
        help="Skip running battles and only print the current DuckDB leaderboard.",
    )

    args = parser.parse_args(argv)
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
        with MetricsStore(args.db) as store:
            rows = store.get_leaderboard(opponent_name=args.opponent)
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
        )
    )
    print(format_leaderboard_table(rows))


if __name__ == "__main__":
    main()
