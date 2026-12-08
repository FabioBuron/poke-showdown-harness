"""Round-robin Bradley-Terry Elo tournament runner for Pokémon Showdown agents."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ServerConfiguration,
)
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer

from poke_harness.agents.nn_agent import NNHarnessPlayer

DEFAULT_BATTLE_FORMAT = "gen1randombattle"


def _extract_nn_checkpoint_path(spec: str) -> str:
    """Extract and validate a checkpoint path from an ``nn:<path>`` specifier."""
    ckpt_path = spec.removeprefix("nn:").strip()
    if not ckpt_path:
        raise ValueError(
            f"Invalid neural network specifier '{spec}': expected 'nn:<path>'."
        )
    return ckpt_path


def canonical_agent_name(spec: str) -> str:
    """Return the canonical display name for a CLI agent specifier."""
    if spec in {"random", "heuristic"}:
        return spec
    if spec.startswith("nn:"):
        ckpt_path = _extract_nn_checkpoint_path(spec)
        return f"nn:{Path(ckpt_path).name}"
    raise ValueError(
        f"Unsupported agent '{spec}'. Supported options: 'random', 'heuristic', 'nn:<path>'."
    )


def resolve_agent_names(specs: list[str]) -> list[str]:
    """Resolve canonical names for a list of agent specs, disambiguating duplicates."""
    base_names = [canonical_agent_name(spec) for spec in specs]
    counts: dict[str, int] = {}
    for name in base_names:
        counts[name] = counts.get(name, 0) + 1

    seen: dict[str, int] = {}
    resolved: list[str] = []
    for name in base_names:
        if counts[name] == 1:
            resolved.append(name)
        else:
            idx = seen.get(name, 0) + 1
            seen[name] = idx
            resolved.append(f"{name}#{idx}")
    return resolved


def resolve_anchor_index(anchor: str, specs: list[str], names: list[str]) -> int:
    """Match ``anchor`` against canonical names or raw specs and return its index."""
    if anchor in names:
        return names.index(anchor)
    if anchor in specs:
        return specs.index(anchor)
    raise ValueError(
        f"Anchor '{anchor}' did not match any agent spec {specs} or name {names}."
    )


def build_tournament_player(
    spec: str,
    *,
    agent_label: str,
    battle_format: str,
    server_configuration: ServerConfiguration,
    account_configuration: AccountConfiguration,
    max_concurrent_battles: int,
) -> Player:
    """Instantiate a fresh Player for a single round-robin pairing."""
    if spec == "random":
        return RandomPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            account_configuration=account_configuration,
            max_concurrent_battles=max_concurrent_battles,
        )
    if spec == "heuristic":
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            account_configuration=account_configuration,
            max_concurrent_battles=max_concurrent_battles,
        )
    if spec.startswith("nn:"):
        ckpt_path = _extract_nn_checkpoint_path(spec)
        return NNHarnessPlayer(
            agent_name=agent_label,
            metrics_store=None,
            checkpoint_path=ckpt_path,
            deterministic=True,
            battle_format=battle_format,
            server_configuration=server_configuration,
            account_configuration=account_configuration,
            max_concurrent_battles=max_concurrent_battles,
        )
    raise ValueError(
        f"Unsupported agent '{spec}'. Supported options: 'random', 'heuristic', 'nn:<path>'."
    )


def fit_bradley_terry_elo(
    wins: np.ndarray,
    games: np.ndarray,
    *,
    anchor_idx: int,
    anchor_elo: float = 1500.0,
    prior_win: float = 0.25,
    tol: float = 1e-9,
    max_iter: int = 2000,
) -> np.ndarray:
    """Fit Bradley-Terry Elo ratings via Hunter (2004) MM algorithm with draw prior.

    Adds ``prior_win`` wins and ``2 * prior_win`` games to every played pair
    (``games[i, j] > 0``) to guarantee strict concavity and finite Elo ratings even
    on 100-0 sweeps.
    """
    wins_arr = np.asarray(wins, dtype=np.float64)
    games_arr = np.asarray(games, dtype=np.float64)
    n_agents = wins_arr.shape[0]
    if wins_arr.shape != (n_agents, n_agents) or games_arr.shape != (n_agents, n_agents):
        raise ValueError("wins and games must be square matrices of identical shape.")
    if not (0 <= anchor_idx < n_agents):
        raise ValueError(f"anchor_idx {anchor_idx} out of range [0, {n_agents}).")

    played = games_arr > 0
    np.fill_diagonal(played, False)
    eff_wins = np.where(played, wins_arr + prior_win, 0.0)
    eff_games = np.where(played, games_arr + 2.0 * prior_win, 0.0)

    p = np.ones(n_agents, dtype=np.float64)
    w_total = eff_wins.sum(axis=1)

    for _ in range(max_iter):
        p_sum = p[:, None] + p[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.where(played, eff_games / p_sum, 0.0).sum(axis=1)
        p_new = np.where(denom > 0.0, w_total / denom, p)
        p_new = np.maximum(p_new, 1e-15)
        p_new = p_new / p_new[anchor_idx]

        diff = np.max(np.abs(np.log(p_new) - np.log(p)))
        p = p_new
        if diff < tol:
            break

    elo = anchor_elo + 400.0 * np.log10(p / p[anchor_idx])
    elo[anchor_idx] = float(anchor_elo)
    return elo


def bootstrap_bradley_terry_elo(
    wins: np.ndarray,
    games: np.ndarray,
    *,
    anchor_idx: int,
    anchor_elo: float = 1500.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    prior_win: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 95% parametric bootstrap confidence intervals for Bradley-Terry Elo."""
    wins_arr = np.asarray(wins, dtype=np.float64)
    games_arr = np.asarray(games, dtype=np.float64)
    n_agents = wins_arr.shape[0]

    if n_bootstrap <= 0:
        point = fit_bradley_terry_elo(
            wins_arr,
            games_arr,
            anchor_idx=anchor_idx,
            anchor_elo=anchor_elo,
            prior_win=prior_win,
        )
        return point.copy(), point.copy()

    rng = np.random.default_rng(seed)
    samples = np.empty((n_bootstrap, n_agents), dtype=np.float64)
    played_pairs = [
        (i, j, int(round(games_arr[i, j])), float(wins_arr[i, j] / games_arr[i, j]))
        for i in range(n_agents)
        for j in range(i + 1, n_agents)
        if games_arr[i, j] > 0
    ]

    for b in range(n_bootstrap):
        b_wins = np.zeros((n_agents, n_agents), dtype=np.float64)
        for i, j, n_games, p_ij in played_pairs:
            p_clamped = min(max(p_ij, 0.0), 1.0)
            w_ij = float(rng.binomial(n_games, p_clamped))
            b_wins[i, j] = w_ij
            b_wins[j, i] = float(n_games) - w_ij
        samples[b] = fit_bradley_terry_elo(
            b_wins,
            games_arr,
            anchor_idx=anchor_idx,
            anchor_elo=anchor_elo,
            prior_win=prior_win,
        )

    ci_low = np.percentile(samples, 2.5, axis=0)
    ci_high = np.percentile(samples, 97.5, axis=0)
    ci_low[anchor_idx] = float(anchor_elo)
    ci_high[anchor_idx] = float(anchor_elo)
    return ci_low, ci_high


def _summarize_pair_battles(player_a: Player) -> tuple[int, int, int, float]:
    """Return (wins_a, wins_b, draws, avg_margin_a) from player_a's finished battles."""
    wins_a = 0
    wins_b = 0
    draws = 0
    margins: list[int] = []

    for battle in player_a.battles.values():
        if battle.won is True:
            wins_a += 1
        elif battle.lost is True or battle.won is False:
            wins_b += 1
        else:
            draws += 1

        my_remaining = sum(1 for p in battle.team.values() if not p.fainted)
        total_opp = max(battle.max_team_size or 6, len(battle.opponent_team))
        fainted_opp = sum(1 for p in battle.opponent_team.values() if p.fainted)
        opp_remaining = max(0, total_opp - fainted_opp)
        margins.append(my_remaining - opp_remaining)

    avg_margin_a = float(sum(margins) / len(margins)) if margins else 0.0
    return wins_a, wins_b, draws, avg_margin_a


def build_tournament_results(
    *,
    specs: list[str],
    names: list[str],
    wins: np.ndarray,
    games: np.ndarray,
    margins: np.ndarray,
    anchor_idx: int,
    anchor_elo: float,
    n_bootstrap: int,
    seed: int,
    games_per_pair: int,
    max_concurrent: int,
    battle_format: str,
) -> dict[str, Any]:
    """Fit Elo ratings + bootstrap CIs and assemble the structured output payload."""
    elo = fit_bradley_terry_elo(
        wins,
        games,
        anchor_idx=anchor_idx,
        anchor_elo=anchor_elo,
    )
    ci_low, ci_high = bootstrap_bradley_terry_elo(
        wins,
        games,
        anchor_idx=anchor_idx,
        anchor_elo=anchor_elo,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    n_agents = len(names)
    rankings: list[dict[str, Any]] = []
    for i in range(n_agents):
        total_wins = float(wins[i].sum())
        total_games = int(games[i].sum())
        overall_wr = total_wins / total_games if total_games > 0 else 0.0
        played_js = [j for j in range(n_agents) if i != j and games[i, j] > 0]
        if played_js:
            avg_margin = float(
                sum(margins[i, j] * games[i, j] for j in played_js) / total_games
            )
        else:
            avg_margin = 0.0

        rankings.append(
            {
                "agent": names[i],
                "spec": specs[i],
                "elo": round(float(elo[i]), 2),
                "ci_low": round(float(ci_low[i]), 2),
                "ci_high": round(float(ci_high[i]), 2),
                "total_wins": round(total_wins, 2),
                "total_games": total_games,
                "overall_wr": round(overall_wr, 4),
                "avg_margin": round(avg_margin, 3),
            }
        )

    rankings.sort(key=lambda r: r["elo"], reverse=True)

    win_rates_matrix: list[list[float | None]] = []
    margins_matrix: list[list[float | None]] = []
    for i in range(n_agents):
        wr_row: list[float | None] = []
        m_row: list[float | None] = []
        for j in range(n_agents):
            if i == j or games[i, j] <= 0:
                wr_row.append(None)
                m_row.append(None)
            else:
                wr_row.append(round(float(wins[i, j] / games[i, j]), 4))
                m_row.append(round(float(margins[i, j]), 3))
        win_rates_matrix.append(wr_row)
        margins_matrix.append(m_row)

    return {
        "metadata": {
            "battle_format": battle_format,
            "games_per_pair": games_per_pair,
            "max_concurrent": max_concurrent,
            "anchor": names[anchor_idx],
            "anchor_elo": anchor_elo,
            "bootstrap": n_bootstrap,
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "agents": names,
            "specs": specs,
        },
        "rankings": rankings,
        "pairwise": {
            "agents": names,
            "wins": [[round(float(wins[i, j]), 2) for j in range(n_agents)] for i in range(n_agents)],
            "games": [[int(games[i, j]) for j in range(n_agents)] for i in range(n_agents)],
            "win_rates": win_rates_matrix,
            "margins": margins_matrix,
        },
    }


def format_elo_report(results: dict[str, Any]) -> str:
    """Format the Elo ranking table and pairwise win-rate matrix for console output."""
    rankings = results["rankings"]
    headers = ["Rank", "Agent", "Elo", "95% CI", "Wins/Games", "Overall WR", "Avg Margin"]
    rows = [
        [
            str(idx + 1),
            r["agent"],
            f"{r['elo']:.1f}",
            f"[{r['ci_low']:.1f}, {r['ci_high']:.1f}]",
            f"{r['total_wins']:.1f}/{r['total_games']}"
            if r["total_wins"] % 1 != 0
            else f"{int(r['total_wins'])}/{r['total_games']}",
            f"{r['overall_wr'] * 100:.1f}%",
            f"{r['avg_margin']:+.2f}",
        ]
        for idx, r in enumerate(rankings)
    ]

    widths = [
        max(len(headers[c]), *(len(row[c]) for row in rows))
        for c in range(len(headers))
    ]
    right_aligned = {0, 2, 4, 5, 6}

    def _fmt(cols: list[str]) -> str:
        return " | ".join(
            cols[c].rjust(widths[c]) if c in right_aligned else cols[c].ljust(widths[c])
            for c in range(len(cols))
        )

    lines = [
        "=== Bradley-Terry Elo Rankings ===",
        _fmt(headers),
        "-+-".join("-" * w for w in widths),
        *(_fmt(row) for row in rows),
        "",
        "=== Pairwise Win-Rate Matrix (row vs col) ===",
    ]

    agents = results["pairwise"]["agents"]
    win_rates = results["pairwise"]["win_rates"]
    col_width = max(8, *(len(a) for a in agents))
    header_cells = ["Agent".ljust(col_width), *(a.rjust(col_width) for a in agents)]
    lines.append(" | ".join(header_cells))
    lines.append("-+-".join("-" * col_width for _ in range(len(agents) + 1)))
    for i, agent in enumerate(agents):
        cells = [agent.ljust(col_width)]
        for j in range(len(agents)):
            val = win_rates[i][j]
            cells.append(("--" if val is None else f"{val * 100:.1f}%").rjust(col_width))
        lines.append(" | ".join(cells))

    return "\n".join(lines)


async def run_tournament(
    *,
    specs: list[str],
    games_per_pair: int,
    max_concurrent: int,
    anchor: str,
    anchor_elo: float,
    n_bootstrap: int,
    seed: int,
    port: str,
    out_path: str,
    battle_format: str = DEFAULT_BATTLE_FORMAT,
) -> dict[str, Any]:
    """Execute the full round-robin tournament and write results to JSON."""
    names = resolve_agent_names(specs)
    anchor_idx = resolve_anchor_index(anchor, specs, names)
    n_agents = len(specs)

    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )

    wins = np.zeros((n_agents, n_agents), dtype=np.float64)
    games = np.zeros((n_agents, n_agents), dtype=np.float64)
    margins = np.zeros((n_agents, n_agents), dtype=np.float64)

    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            tag = uuid.uuid4().hex[:6]
            acc_a = AccountConfiguration(f"E{i}v{j}_{tag}", None)
            acc_b = AccountConfiguration(f"E{j}v{i}_{tag}", None)
            player_a = build_tournament_player(
                specs[i],
                agent_label=names[i],
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=acc_a,
                max_concurrent_battles=max_concurrent,
            )
            player_b = build_tournament_player(
                specs[j],
                agent_label=names[j],
                battle_format=battle_format,
                server_configuration=server_config,
                account_configuration=acc_b,
                max_concurrent_battles=max_concurrent,
            )

            try:
                await player_a.battle_against(player_b, n_battles=games_per_pair)
            finally:
                for p in (player_a, player_b):
                    close_fn = getattr(p, "close", None)
                    if callable(close_fn):
                        close_fn()

            wins_a, wins_b, draws, avg_margin_a = _summarize_pair_battles(player_a)
            total = wins_a + wins_b + draws
            wins[i, j] = wins_a + 0.5 * draws
            wins[j, i] = wins_b + 0.5 * draws
            games[i, j] = total
            games[j, i] = total
            margins[i, j] = avg_margin_a
            margins[j, i] = -avg_margin_a

            print(
                f"[Pair {names[i]} vs {names[j]}] "
                f"{wins_a}-{wins_b} (draws={draws}, margin={avg_margin_a:+.2f})",
                flush=True,
            )

    results = build_tournament_results(
        specs=specs,
        names=names,
        wins=wins,
        games=games,
        margins=margins,
        anchor_idx=anchor_idx,
        anchor_elo=anchor_elo,
        n_bootstrap=n_bootstrap,
        seed=seed,
        games_per_pair=games_per_pair,
        max_concurrent=max_concurrent,
        battle_format=battle_format,
    )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for the Elo tournament."""
    parser = argparse.ArgumentParser(
        description="Run a round-robin Bradley-Terry Elo tournament on Pokémon Showdown."
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        required=True,
        help="Agent specifiers ('random', 'heuristic', or 'nn:<ckpt_path>').",
    )
    parser.add_argument(
        "--games-per-pair",
        type=int,
        default=100,
        help="Number of battles per unordered pair (default: 100).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="Max concurrent battles per pairing (default: 8).",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default="heuristic",
        help="Anchor agent spec or canonical name (default: 'heuristic').",
    )
    parser.add_argument(
        "--anchor-elo",
        type=float,
        default=1500.0,
        help="Fixed Elo rating for the anchor agent (default: 1500.0).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Number of parametric bootstrap replicates for 95%% CIs (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling (default: 42).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SHOWDOWN_PORT", "8001"),
        help="Local Pokémon Showdown port (default: SHOWDOWN_PORT or 8001).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/elo_tournament.json",
        help="Output JSON path (default: data/elo_tournament.json).",
    )

    args = parser.parse_args(argv)
    if len(args.agents) < 2:
        parser.error("--agents requires at least 2 agents.")
    if args.games_per_pair < 1:
        parser.error("--games-per-pair must be >= 1.")
    if args.max_concurrent < 1:
        parser.error("--max-concurrent must be >= 1.")
    if args.bootstrap < 0:
        parser.error("--bootstrap must be >= 0.")

    try:
        names = resolve_agent_names(args.agents)
        resolve_anchor_index(args.anchor, args.agents, names)
    except ValueError as exc:
        parser.error(str(exc))

    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    load_dotenv()
    args = parse_args(argv)

    results = asyncio.run(
        run_tournament(
            specs=args.agents,
            games_per_pair=args.games_per_pair,
            max_concurrent=args.max_concurrent,
            anchor=args.anchor,
            anchor_elo=args.anchor_elo,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            port=args.port,
            out_path=args.out,
        )
    )
    print()
    print(format_elo_report(results))


if __name__ == "__main__":
    main()
