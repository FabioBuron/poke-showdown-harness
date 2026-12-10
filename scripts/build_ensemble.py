#!/usr/bin/env python3
"""Build an ``arch='ensemble'`` checkpoint from multiple trained models and benchmark CPU latency."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from poke_harness.agents.nn_model import (
    EnsemblePolicyNet,
    load_checkpoint,
    save_ensemble_checkpoint,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    HistoryTurnState,
    MoveInfo,
    OpponentBenchPokemonState,
)


def _make_benchmark_battle_state() -> BattleState:
    """Construct a realistic Gen 1 Random Battle state for latency benchmarking."""
    moves = [
        MoveInfo(
            id="thunderbolt",
            type="electric",
            category="special",
            base_power=95,
            accuracy=1.0,
            type_multiplier=1.0,
            is_stab=True,
            expected_damage=0.38,
            accuracy_weighted_damage=0.38,
        ),
        MoveInfo(
            id="thunderwave",
            type="electric",
            category="status",
            base_power=0,
            accuracy=1.0,
            type_multiplier=1.0,
            is_stab=False,
            inflicts_paralyze=True,
        ),
        MoveInfo(
            id="icebeam",
            type="ice",
            category="special",
            base_power=95,
            accuracy=1.0,
            type_multiplier=2.0,
            is_stab=False,
            expected_damage=0.52,
            accuracy_weighted_damage=0.52,
        ),
        MoveInfo(
            id="recover",
            type="normal",
            category="status",
            base_power=0,
            accuracy=1.0,
            type_multiplier=1.0,
            is_stab=False,
            is_heal=True,
            heal_net_gain=0.32,
        ),
    ]
    my_bench = [
        BenchPokemonState(
            species=f"benchmon{i}",
            hp_fraction=1.0 - 0.1 * i,
            types=["normal"],
            status="par" if i == 1 else None,
            fainted=(i == 4),
            offensive_multiplier=1.0,
            defensive_multiplier=1.0,
            can_switch=(i != 4),
        )
        for i in range(5)
    ]
    opp_bench = [
        OpponentBenchPokemonState(
            species=f"oppbench{i}",
            hp_fraction=0.75 - 0.2 * i,
            is_fainted=(i == 2),
            is_paralyzed=(i == 0),
        )
        for i in range(3)
    ]
    history = [
        HistoryTurnState(
            exists=1.0,
            my_dmg_dealt_frac=0.25,
            opp_dmg_dealt_frac=0.18,
        )
        for _ in range(4)
    ]
    return BattleState(
        turn=8,
        my_active=ActivePokemonState(
            species="starmie",
            hp_fraction=0.82,
            types=["water", "psychic"],
            status=None,
            boosts={"spa": 0, "spe": 0},
            base_speed=115,
        ),
        my_moves=moves,
        my_bench=my_bench,
        opponent_active=ActivePokemonState(
            species="tauros",
            hp_fraction=0.64,
            types=["normal"],
            status="par",
            boosts={},
            base_speed=110,
        ),
        opponent_remaining_pokemon=5,
        force_switch=False,
        opp_unrevealed_count=2,
        opponent_bench=opp_bench,
        history=history,
    )


def benchmark_ensemble_latency(
    ensemble: EnsemblePolicyNet,
    num_turns: int,
) -> dict[str, float]:
    """Measure single-turn CPU inference latency in milliseconds."""
    torch.set_num_threads(1)
    ensemble.eval()
    state = _make_benchmark_battle_state()
    mask = torch.ones(ACTION_SPACE_SIZE, dtype=torch.bool)

    with torch.inference_mode():
        for _ in range(10):
            probs = ensemble.select_probs_from_state(state, mask)
            _ = int(probs.argmax(dim=-1).item())

        latencies_ms: list[float] = []
        for _ in range(num_turns):
            t0 = time.perf_counter()
            probs = ensemble.select_probs_from_state(state, mask)
            _ = int(probs.argmax(dim=-1).item())
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ensemble checkpoint creation."""
    parser = argparse.ArgumentParser(
        description="Combine multiple trained checkpoints into an EnsemblePolicyNet .pt file."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Two or more input checkpoint paths to ensemble.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative ensemble weights matching --models (default: equal).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Output path for the combined ensemble checkpoint.",
    )
    parser.add_argument(
        "--benchmark-latency",
        type=int,
        default=300,
        help="Number of single-turn CPU inference iterations to benchmark (default: 300, 0 to skip).",
    )
    args = parser.parse_args(argv)
    if len(args.models) < 2:
        parser.error("--models requires at least 2 checkpoint paths.")
    for model_path in args.models:
        if not Path(model_path).is_file():
            parser.error(f"Model checkpoint not found: {model_path!r}")
    if args.weights is not None:
        if len(args.weights) != len(args.models):
            parser.error(
                f"--weights count ({len(args.weights)}) must match --models count ({len(args.models)})."
            )
        if any(w < 0.0 for w in args.weights) or sum(args.weights) <= 0.0:
            parser.error("--weights must be non-negative and sum to > 0.")
    if args.benchmark_latency < 0:
        parser.error("--benchmark-latency must be >= 0.")
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    save_ensemble_checkpoint(args.save_path, args.models, weights=args.weights)
    loaded = load_checkpoint(args.save_path, device="cpu")
    if not isinstance(loaded, EnsemblePolicyNet):
        raise RuntimeError(
            f"Expected EnsemblePolicyNet after reload, got {type(loaded).__name__}"
        )
    print(
        f"Saved ensemble ({len(loaded.models)} models, weights={loaded.weights.tolist()}) "
        f"to {args.save_path}",
        flush=True,
    )
    if args.benchmark_latency > 0:
        stats = benchmark_ensemble_latency(loaded, args.benchmark_latency)
        print(
            f"CPU latency ({args.benchmark_latency} turns, OMP_NUM_THREADS=1): "
            f"median={stats['median_ms']:.2f} ms | "
            f"mean={stats['mean_ms']:.2f} ms | "
            f"p95={stats['p95_ms']:.2f} ms",
            flush=True,
        )
        if stats["median_ms"] > 15.0 or stats["p95_ms"] > 15.0:
            print(
                f"[WARNING] Ensemble CPU latency exceeds 15.0 ms/turn target "
                f"(median={stats['median_ms']:.2f} ms, p95={stats['p95_ms']:.2f} ms).",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
