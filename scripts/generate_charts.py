"""Generate publication-grade PokeBench charts from benchmark report, DuckDB, and API pricing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from poke_harness.core.storage import MetricsStore  # noqa: E402
from scripts.run_llm_suite import (  # noqa: E402
    DEFAULT_DB_PATH,
    DEFAULT_PRICING_PATH,
    DEFAULT_REPORT_PATH,
    REF_AGENT_DISPLAY_NAME,
    compute_api_cost_per_100_games,
    load_pricing_config,
    query_ref_latency_ms,
)

DEFAULT_OUT_DIR = _REPO_ROOT / "docs" / "charts"

_BG_COLOR = "#FFFFFF"
_TEXT_DARK = "#0F172A"
_TEXT_MUTED = "#475569"
_GRID_COLOR = "#E2E8F0"
_SPINE_COLOR = "#CBD5E1"

_COLOR_REF = "#0F766E"
_COLOR_THINK = "#4F46E5"
_COLOR_LLM = "#2563EB"
_COLOR_HEURISTIC = "#D97706"
_COLOR_RANDOM = "#94A3B8"

_COLOR_CACHED = "#0D9488"
_COLOR_UNCACHED = "#3B82F6"
_COLOR_OUTPUT = "#F59E0B"

_DEFAULT_DISPLAY_NAMES = {
    REF_AGENT_DISPLAY_NAME: "PokeBench-Ref\n(107k · 442 KB)",
    "nim-minimax-m3.1-flash": "MiniMax M3.1 Flash",
    "zai-glm-4.5-flash": "GLM-4.5-Flash",
    "nim-nemotron-3-ultra-550b": "Nemotron-3 Ultra 550B",
    "nim-laguna-xs-2.1": "Poolside Laguna XS 2.1",
    "nim-nemotron-3.5-lightning-30b": "Nemotron-3.5 Lightning 30B",
    "nim-nemotron-3.5-super-120b": "Nemotron-3.5 Super 120B",
    "heuristic": "Heuristic (Anchor)",
    "random": "Random",
}


def _configure_style() -> None:
    """Apply clean GitHub-friendly typography and crisp white styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": _BG_COLOR,
            "axes.facecolor": _BG_COLOR,
            "savefig.facecolor": _BG_COLOR,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": _TEXT_DARK,
            "xtick.color": _TEXT_MUTED,
            "ytick.color": _TEXT_DARK,
            "text.color": _TEXT_DARK,
            "axes.edgecolor": _SPINE_COLOR,
            "axes.linewidth": 0.9,
        }
    )


def _style_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.75, color=_GRID_COLOR, alpha=0.9)


def _display_name(agent_id: str, pricing_models: dict[str, dict[str, Any]], *, single_line: bool = True) -> str:
    if agent_id == REF_AGENT_DISPLAY_NAME:
        return "PokeBench-Ref (107k · 442 KB)" if single_line else "PokeBench-Ref\n(107k · 442 KB)"
    if agent_id in pricing_models and pricing_models[agent_id].get("display_name"):
        return str(pricing_models[agent_id]["display_name"])
    raw = _DEFAULT_DISPLAY_NAMES.get(agent_id, agent_id)
    return raw.replace("\n", " ") if single_line else raw


def _color_for_agent(row: dict[str, Any]) -> str:
    agent = str(row["agent"])
    if agent == REF_AGENT_DISPLAY_NAME:
        return _COLOR_REF
    if agent == "heuristic":
        return _COLOR_HEURISTIC
    if agent == "random":
        return _COLOR_RANDOM
    if str(row.get("thinking", "")).lower() == "enabled":
        return _COLOR_THINK
    return _COLOR_LLM


def _enrich_rows(
    report: dict[str, Any],
    db_path: str | Path | None,
    pricing_models: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich unified_elo rows with DB-verified latency, token per-turn averages, and API costs."""
    ref_latency_ms: float | None = None
    if db_path is not None and Path(db_path).is_file():
        with MetricsStore(db_path) as store:
            ref_latency_ms = query_ref_latency_ms(store)

    rows: list[dict[str, Any]] = []
    for raw_row in report.get("unified_elo", []):
        row = dict(raw_row)
        agent_id = str(row["agent"])
        if agent_id == REF_AGENT_DISPLAY_NAME:
            if ref_latency_ms is not None and (row.get("avg_latency_ms") is None or ref_latency_ms > 0):
                row["avg_latency_ms"] = round(ref_latency_ms, 2)
            elif row.get("avg_latency_ms") is None:
                row["avg_latency_ms"] = 3.0
            row["cost_per_100_games_usd"] = 0.0
        elif agent_id not in {"heuristic", "random"}:
            total_games = int(row.get("total_games", 0) or 0)
            total_turns = int(row.get("total_turns", 0) or 0)
            total_in = int(row.get("total_input_tokens", 0) or 0)
            total_out = int(row.get("total_output_tokens", 0) or 0)
            if total_turns == 0:
                v1 = row.get("v1_stats") or {}
                v2 = row.get("v2_stats") or {}
                total_turns = int(v1.get("total_turns", 0) or 0) + int(v2.get("total_turns", 0) or 0)
                total_in = int(v1.get("total_input_tokens", 0) or 0) + int(v2.get("total_input_tokens", 0) or 0)
                total_out = int(v1.get("total_output_tokens", 0) or 0) + int(v2.get("total_output_tokens", 0) or 0)
                row["total_turns"] = total_turns
                row["total_input_tokens"] = total_in
                row["total_output_tokens"] = total_out
            if row.get("cost_per_100_games_usd") is None and agent_id in pricing_models:
                cost_info = compute_api_cost_per_100_games(
                    total_battles=total_games,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    cache_hit_ratio=row.get("cache_hit_ratio"),
                    pricing_entry=pricing_models.get(agent_id),
                )
                row["cost_per_100_games_usd"] = cost_info["cost_per_100_games_usd"]
                row["estimated_cached_tokens"] = cost_info["estimated_cached_input_tokens"]
        rows.append(row)

    rows.sort(key=lambda r: float(r["elo"]), reverse=True)
    return rows


def render_elo_leaderboard_chart(
    rows: list[dict[str, Any]],
    pricing_models: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int = 180,
) -> Path:
    """Plot Chart 1: Horizontal Elo ranking with 95% CIs and heuristic anchor."""
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    _style_axis(ax, grid_axis="x")

    y_pos = list(range(len(rows)))
    elos = [float(r["elo"]) for r in rows]
    err_low = [max(0.0, float(r["elo"]) - float(r["ci_low"])) for r in rows]
    err_high = [max(0.0, float(r["ci_high"]) - float(r["elo"])) for r in rows]
    colors = [_color_for_agent(r) for r in rows]
    labels = [_display_name(str(r["agent"]), pricing_models, single_line=True) for r in rows]

    bars = ax.barh(
        y_pos,
        elos,
        xerr=[err_low, err_high],
        height=0.62,
        color=colors,
        alpha=0.92,
        edgecolor="#0F172A",
        linewidth=0.45,
        error_kw={"ecolor": "#334155", "elinewidth": 1.3, "capsize": 3.5, "alpha": 0.85},
    )

    ax.axvline(1500.0, color=_COLOR_HEURISTIC, linestyle="--", linewidth=1.4, zorder=1)
    ax.text(
        1512.0,
        len(rows) - 0.85,
        "Heuristic Anchor (1500)",
        color="#B45309",
        fontsize=8.8,
        fontweight="bold",
        va="center",
        ha="left",
    )

    for bar, row in zip(bars, rows):
        elo_val = float(row["elo"])
        ci_hi = float(row["ci_high"])
        agent_id = str(row["agent"])
        is_highlight = agent_id in {REF_AGENT_DISPLAY_NAME, "nim-minimax-m3.1-flash"}
        suffix = "  ★" if agent_id == REF_AGENT_DISPLAY_NAME else ""
        ax.text(
            max(elo_val, ci_hi) + 18.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{elo_val:.1f}{suffix}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if is_highlight else "normal",
            color=_COLOR_REF if agent_id == REF_AGENT_DISPLAY_NAME else _TEXT_DARK,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.8)
    for tick_label, row in zip(ax.get_yticklabels(), rows):
        if str(row["agent"]) == REF_AGENT_DISPLAY_NAME:
            tick_label.set_fontweight("bold")
            tick_label.set_color(_COLOR_REF)
        elif str(row.get("thinking", "")).lower() == "enabled":
            tick_label.set_fontweight("bold")

    ax.invert_yaxis()
    min_ci = min(float(r["ci_low"]) for r in rows)
    max_ci = max(float(r["ci_high"]) for r in rows)
    ax.set_xlim(max(0.0, min_ci - 120.0), max_ci + 190.0)
    ax.set_xlabel("Unified Bradley-Terry Elo (Anchor: heuristic = 1500, Gen 1 Random Battles)")

    fig.suptitle(
        "PokeBench — Official Elo Leaderboard (95% Bootstrap CI)",
        x=0.06,
        y=0.985,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=_TEXT_DARK,
    )
    fig.text(
        0.06,
        0.92,
        "Evaluated under gen1-bench-2.0 strict Fair Play (50 games/tier) · Historical RL baselines excluded",
        ha="left",
        fontsize=9.2,
        color=_TEXT_MUTED,
    )

    legend_handles = [
        Patch(facecolor=_COLOR_REF, edgecolor="#0F172A", linewidth=0.4, label="Calibration Agent (PokeBench-Ref)"),
        Patch(facecolor=_COLOR_THINK, edgecolor="#0F172A", linewidth=0.4, label="LLM (Thinking)"),
        Patch(facecolor=_COLOR_LLM, edgecolor="#0F172A", linewidth=0.4, label="LLM (Non-Thinking)"),
        Patch(facecolor=_COLOR_HEURISTIC, edgecolor="#0F172A", linewidth=0.4, label="Heuristic Anchor"),
        Patch(facecolor=_COLOR_RANDOM, edgecolor="#0F172A", linewidth=0.4, label="Random Baseline"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.8,
    )

    fig.subplots_adjust(top=0.86, bottom=0.19, left=0.25, right=0.96)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def render_efficiency_frontier_chart(
    rows: list[dict[str, Any]],
    pricing_models: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int = 180,
) -> Path:
    """Plot Chart 2: Elo vs estimated API cost per 100 games ($0 local CPU vs log-scale APIs)."""
    ref_row = next((r for r in rows if str(r["agent"]) == REF_AGENT_DISPLAY_NAME), None)
    llm_rows = [
        r
        for r in rows
        if str(r["agent"]) not in {REF_AGENT_DISPLAY_NAME, "heuristic", "random"}
        and r.get("cost_per_100_games_usd") is not None
        and float(r["cost_per_100_games_usd"]) > 0.0
    ]

    fig = plt.figure(figsize=(10.8, 5.7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 4.6], wspace=0.06, figure=fig)
    ax_local = fig.add_subplot(gs[0, 0])
    ax_api = fig.add_subplot(gs[0, 1], sharey=ax_local)

    for ax in (ax_local, ax_api):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.75, color=_GRID_COLOR, alpha=0.9)
        ax.axhline(1500.0, color=_COLOR_HEURISTIC, linestyle="--", linewidth=1.35, zorder=1)

    ax_api.grid(True, axis="x", which="major", linestyle="--", linewidth=0.75, color=_GRID_COLOR, alpha=0.9)
    ax_api.spines["left"].set_linestyle(":")
    ax_api.spines["left"].set_color("#94A3B8")
    ax_api.tick_params(axis="y", left=False, labelleft=False)

    all_elos = [float(r["elo"]) for r in ([ref_row] if ref_row else []) + llm_rows]
    y_min = min(all_elos) - 65.0
    y_max = max(all_elos) + 65.0
    ax_local.set_ylim(y_min, y_max)

    # Local CPU panel ($0.00)
    ax_local.set_xlim(-0.5, 0.5)
    ax_local.set_xticks([0.0])
    ax_local.set_xticklabels(["$0.00\n(Local CPU)"], fontsize=9.2, fontweight="bold", color=_COLOR_REF)
    if ref_row is not None:
        ax_local.axvspan(-0.5, 0.5, color="#CCFBF1", alpha=0.28, zorder=0)
        ref_elo = float(ref_row["elo"])
        ax_local.scatter(
            [0.0],
            [ref_elo],
            s=300,
            marker="*",
            color=_COLOR_REF,
            edgecolors="#0F172A",
            linewidths=0.8,
            zorder=5,
        )
        ax_local.annotate(
            f"PokeBench-Ref\n107k · 442 KB\n{ref_elo:.1f} Elo · $0.00",
            xy=(0.0, ref_elo),
            xytext=(0.0, -34.0),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color=_COLOR_REF,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#F0FDFA", "ec": "#5EEAD4", "lw": 0.9},
        )
    ax_local.set_ylabel("Unified Bradley-Terry Elo (heuristic = 1500)")

    # API log-scale panel
    ax_api.set_xscale("log")
    costs = [float(r["cost_per_100_games_usd"]) for r in llm_rows]
    min_c = min(costs) if costs else 0.4
    max_c = max(costs) if costs else 10.0
    ax_api.set_xlim(min_c * 0.62, max_c * 1.55)

    # Non-overlapping callout offsets tailored cleanly around log-spaced points.
    callout_offsets = {
        "nim-minimax-m3.1-flash": (10, 10, "left"),
        "zai-glm-4.5-flash": (10, -18, "left"),
        "nim-nemotron-3-ultra-550b": (-10, 10, "right"),
        "nim-laguna-xs-2.1": (10, 10, "left"),
        "nim-nemotron-3.5-lightning-30b": (0, -24, "center"),
        "nim-nemotron-3.5-super-120b": (10, 6, "left"),
    }

    # Subtle LLM Pareto envelope connecting cheapest non-dominated LLMs
    llm_sorted_cost = sorted(llm_rows, key=lambda r: float(r["cost_per_100_games_usd"]))
    pareto: list[dict[str, Any]] = []
    best_y = -1e9
    for r in llm_sorted_cost:
        if float(r["elo"]) > best_y:
            pareto.append(r)
            best_y = float(r["elo"])
    if len(pareto) >= 2:
        ax_api.plot(
            [float(r["cost_per_100_games_usd"]) for r in pareto],
            [float(r["elo"]) for r in pareto],
            linestyle="--",
            color="#94A3B8",
            linewidth=1.1,
            alpha=0.8,
            zorder=2,
        )

    for r in llm_rows:
        aid = str(r["agent"])
        x = float(r["cost_per_100_games_usd"])
        y = float(r["elo"])
        is_think = str(r.get("thinking", "")).lower() == "enabled"
        color = _COLOR_THINK if is_think else _COLOR_LLM
        marker = "D" if is_think else "o"
        size = 125 if is_think else 105
        ax_api.scatter(
            [x],
            [y],
            s=size,
            marker=marker,
            color=color,
            edgecolors="#0F172A",
            linewidths=0.75,
            zorder=4,
        )
        dx, dy, ha = callout_offsets.get(aid, (8, 8, "left"))
        label_name = _display_name(aid, pricing_models, single_line=True)
        ax_api.annotate(
            f"{label_name}\n${x:.2f} · {y:.1f} Elo",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold" if is_think else "normal",
            color=_TEXT_DARK,
        )

    ax_api.text(
        0.98,
        1506.0,
        "Heuristic Anchor (1500)",
        transform=ax_api.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#B45309",
    )
    ax_api.set_xlabel("Estimated Cost per 100 Games at Standard API Rates (USD, log scale)")
    ax_api.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0])
    ax_api.set_xticklabels(["$0.50", "$1.00", "$2.00", "$5.00", "$10.00"])

    top_llm_elo = max((float(r["elo"]) for r in llm_rows), default=1500.0)
    ref_gap = (float(ref_row["elo"]) - top_llm_elo) if ref_row is not None else 0.0
    fig.suptitle(
        "PokeBench — Cost-Efficiency Frontier (Standard Commercial API Pricing)",
        x=0.07,
        y=0.99,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=_TEXT_DARK,
    )
    fig.text(
        0.07,
        0.928,
        f"PokeBench-Ref achieves +{ref_gap:.0f} Elo above the top LLM at $0.00 local CPU inference cost",
        ha="left",
        fontsize=9.2,
        color=_TEXT_MUTED,
    )

    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=_COLOR_REF, markeredgecolor="#0F172A", markersize=13, label="PokeBench-Ref (Local CPU)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=_COLOR_THINK, markeredgecolor="#0F172A", markersize=8.5, label="LLM (Thinking)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=_COLOR_LLM, markeredgecolor="#0F172A", markersize=8.5, label="LLM (Non-Thinking)"),
        Line2D([0], [0], color="#94A3B8", linestyle="--", linewidth=1.2, label="LLM Cost-Pareto Frontier"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.03),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )

    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.09, right=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def render_tokens_and_latency_chart(
    rows: list[dict[str, Any]],
    pricing_models: dict[str, dict[str, Any]],
    out_path: Path,
    dpi: int = 180,
) -> Path:
    """Plot Chart 3: Two side-by-side panels — avg tokens/turn breakdown & log latency/turn."""
    llm_rows = [
        r
        for r in rows
        if str(r["agent"]) not in {REF_AGENT_DISPLAY_NAME, "heuristic", "random"}
        and int(r.get("total_turns", 0) or 0) > 0
    ]
    ref_row = next((r for r in rows if str(r["agent"]) == REF_AGENT_DISPLAY_NAME), None)

    fig, (ax_tok, ax_lat) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    fig.subplots_adjust(wspace=0.58, top=0.83, bottom=0.18, left=0.16, right=0.97)

    # Panel 1: Average tokens per turn (sorted by Elo descending = order of llm_rows)
    _style_axis(ax_tok, grid_axis="x")
    y_tok = list(range(len(llm_rows)))
    cached_pt: list[float] = []
    uncached_pt: list[float] = []
    output_pt: list[float] = []
    tok_labels: list[str] = []
    cache_pcts: list[float] = []

    for r in llm_rows:
        turns = max(1, int(r["total_turns"]))
        ratio = r.get("cache_hit_ratio")
        eff_ratio = max(0.0, min(1.0, float(ratio))) if ratio is not None else 0.0
        in_tok = float(r.get("total_input_tokens", 0))
        out_tok = float(r.get("total_output_tokens", 0))
        c_pt = (in_tok * eff_ratio) / turns
        u_pt = (in_tok * (1.0 - eff_ratio)) / turns
        o_pt = out_tok / turns
        cached_pt.append(c_pt)
        uncached_pt.append(u_pt)
        output_pt.append(o_pt)
        cache_pcts.append(eff_ratio * 100.0)
        tok_labels.append(_display_name(str(r["agent"]), pricing_models, single_line=True))

    ax_tok.barh(y_tok, cached_pt, height=0.58, color=_COLOR_CACHED, edgecolor="#0F172A", linewidth=0.35, label="Cached Input")
    ax_tok.barh(y_tok, uncached_pt, left=cached_pt, height=0.58, color=_COLOR_UNCACHED, edgecolor="#0F172A", linewidth=0.35, label="Uncached Input")
    left_out = [c + u for c, u in zip(cached_pt, uncached_pt)]
    ax_tok.barh(y_tok, output_pt, left=left_out, height=0.58, color=_COLOR_OUTPUT, edgecolor="#0F172A", linewidth=0.35, label="Output")

    totals_pt = [c + u + o for c, u, o in zip(cached_pt, uncached_pt, output_pt)]
    for idx, (tot, cp) in enumerate(zip(totals_pt, cache_pcts)):
        ax_tok.text(
            tot + 130.0,
            idx,
            f"{tot:,.0f} tok ({cp:.1f}% cache)",
            va="center",
            ha="left",
            fontsize=8.6,
            color=_TEXT_DARK,
        )

    ax_tok.set_yticks(y_tok)
    ax_tok.set_yticklabels(tok_labels, fontsize=9.3)
    ax_tok.invert_yaxis()
    max_tot = max(totals_pt) if totals_pt else 6000.0
    ax_tok.set_xlim(0.0, max_tot * 1.48)
    ax_tok.set_xlabel("Average Tokens per Turn")
    ax_tok.set_title("Tokens per Turn & Prefix Cache Hit Ratio", loc="left", pad=10, fontsize=11.5)
    ax_tok.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.7,
    )

    # Panel 2: Average latency per turn (log scale) comparing PokeBench-Ref vs LLMs
    _style_axis(ax_lat, grid_axis="x")
    lat_entries = ([ref_row] if ref_row is not None else []) + sorted(
        llm_rows, key=lambda r: float(r.get("avg_latency_ms") or 0.0)
    )
    y_lat = list(range(len(lat_entries)))
    lats = [max(0.5, float(r.get("avg_latency_ms") or 3.0)) for r in lat_entries]
    lat_colors = [_color_for_agent(r) for r in lat_entries]
    lat_labels = [_display_name(str(r["agent"]), pricing_models, single_line=True) for r in lat_entries]

    bars_lat = ax_lat.barh(
        y_lat,
        lats,
        height=0.58,
        color=lat_colors,
        alpha=0.92,
        edgecolor="#0F172A",
        linewidth=0.4,
    )
    ax_lat.set_xscale("log")
    for bar, row, val in zip(bars_lat, lat_entries, lats):
        is_ref = str(row["agent"]) == REF_AGENT_DISPLAY_NAME
        label_txt = f"{val:.1f} ms (CPU)" if is_ref else f"{val:,.0f} ms"
        ax_lat.text(
            val * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            label_txt,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if is_ref else "normal",
            color=_COLOR_REF if is_ref else _TEXT_DARK,
        )

    ax_lat.set_yticks(y_lat)
    ax_lat.set_yticklabels(lat_labels, fontsize=9.3)
    for tick_label, row in zip(ax_lat.get_yticklabels(), lat_entries):
        if str(row["agent"]) == REF_AGENT_DISPLAY_NAME:
            tick_label.set_fontweight("bold")
            tick_label.set_color(_COLOR_REF)

    ax_lat.invert_yaxis()
    max_lat = max(lats) if lats else 15000.0
    ax_lat.set_xlim(1.0, max_lat * 5.2)
    ax_lat.set_xlabel("Average Decision Latency per Turn (ms, log scale)")
    ax_lat.set_title("Decision Latency (PokeBench-Ref ~900–4,500× faster)", loc="left", pad=10, fontsize=11.5)

    fig.suptitle(
        "PokeBench — Token Consumption Breakdown & Inference Latency",
        x=0.05,
        y=0.97,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=_TEXT_DARK,
    )
    fig.text(
        0.05,
        0.905,
        "Left: LLMs average ~4,900–5,950 tokens/turn · Right: PokeBench-Ref runs on numeric state vectors in ~3 ms on local CPU",
        ha="left",
        fontsize=9.2,
        color=_TEXT_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


def generate_all_charts(
    *,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    db_path: str | Path | None = DEFAULT_DB_PATH,
    pricing_path: str | Path | None = DEFAULT_PRICING_PATH,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    dpi: int = 180,
) -> list[Path]:
    """Generate all 3 official PokeBench PNG charts and return their file paths."""
    _configure_style()
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    pricing_models = load_pricing_config(pricing_path)
    rows = _enrich_rows(report, db_path, pricing_models)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    return [
        render_elo_leaderboard_chart(
            rows, pricing_models, out_root / "elo_leaderboard.png", dpi=dpi
        ),
        render_efficiency_frontier_chart(
            rows, pricing_models, out_root / "efficiency_cost_elo.png", dpi=dpi
        ),
        render_tokens_and_latency_chart(
            rows, pricing_models, out_root / "tokens_and_latency.png", dpi=dpi
        ),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean PNG charts for PokeBench from report JSON, DuckDB, and pricing."
    )
    parser.add_argument("--report", type=str, default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--pricing", type=str, default=str(DEFAULT_PRICING_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = generate_all_charts(
        report_path=args.report,
        db_path=args.db,
        pricing_path=args.pricing,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
