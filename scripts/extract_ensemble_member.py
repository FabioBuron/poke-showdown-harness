#!/usr/bin/env python3
"""Extract an individual sub-model from an ``EnsemblePolicyNet`` checkpoint and verify equivalence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from poke_harness.agents.nn_model import (
    EnsemblePolicyNet,
    EntityTransformerNet,
    SlotActorCriticNet,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.features import PRIV_DIM


def extract_ensemble_member(
    ensemble_path: str | Path,
    index: int,
    out_path: str | Path,
) -> dict[str, Any]:
    """Extract sub-model ``index`` from ``ensemble_path``, save to ``out_path``, and verify."""
    ensemble = load_checkpoint(ensemble_path, device="cpu")
    if not isinstance(ensemble, EnsemblePolicyNet):
        raise TypeError(
            f"Expected EnsemblePolicyNet at {ensemble_path!r}, got {type(ensemble).__name__}"
        )
    if index < 0 or index >= len(ensemble.models):
        raise IndexError(
            f"Sub-model index {index} out of range [0, {len(ensemble.models)})"
        )

    member = ensemble.models[index]
    member.eval()
    weight = float(ensemble.weights[index].item())
    save_checkpoint(out_path, member)

    reloaded = load_checkpoint(out_path, device="cpu")
    reloaded.eval()

    orig_params = sum(p.numel() for p in member.parameters())
    reloaded_params = sum(p.numel() for p in reloaded.parameters())
    if orig_params != reloaded_params:
        raise RuntimeError(
            f"Parameter count mismatch after reload: {orig_params} != {reloaded_params}"
        )

    orig_sd = member.state_dict()
    reloaded_sd = reloaded.state_dict()
    if list(orig_sd.keys()) != list(reloaded_sd.keys()):
        raise RuntimeError("state_dict keys mismatch after reload")
    for key in orig_sd:
        if not torch.equal(orig_sd[key], reloaded_sd[key]):
            raise RuntimeError(f"state_dict tensor mismatch on {key!r}")

    fdim = int(getattr(member, "feature_dim", -1))
    if fdim <= 0:
        raise RuntimeError(
            f"Extracted member must have a positive feature_dim, got {fdim}"
        )
    gen = torch.Generator().manual_seed(0)
    obs = torch.rand((2, fdim), generator=gen, dtype=torch.float32)
    priv_obs = (
        torch.rand((2, PRIV_DIM), generator=gen, dtype=torch.float32)
        if getattr(member, "use_privileged_critic", False)
        else None
    )

    with torch.inference_mode():
        orig_logits, orig_val = member(obs, privileged_x=priv_obs)
        rel_logits, rel_val = reloaded(obs, privileged_x=priv_obs)

    max_logits_diff = float((orig_logits - rel_logits).abs().max().item())
    max_val_diff = float((orig_val - rel_val).abs().max().item())
    max_abs_diff = max(max_logits_diff, max_val_diff)
    if max_abs_diff != 0.0:
        raise RuntimeError(
            f"Forward output mismatch after reload: max_abs_diff={max_abs_diff}"
        )

    if isinstance(reloaded, EntityTransformerNet):
        arch = "transformer"
        d_model = reloaded.d_model
        n_layers = reloaded.n_layers
        n_heads = reloaded.n_heads
    elif isinstance(reloaded, SlotActorCriticNet):
        arch = "slot"
        d_model = reloaded.hidden_dim
        n_layers = None
        n_heads = None
    else:
        arch = "mlp"
        d_model = None
        n_layers = None
        n_heads = None

    return {
        "index": index,
        "weight": weight,
        "arch": arch,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "feature_dim": fdim,
        "params": reloaded_params,
        "max_abs_diff": max_abs_diff,
        "out_path": str(out_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ensemble member extraction."""
    parser = argparse.ArgumentParser(
        description="Extract and verify an individual sub-model from an EnsemblePolicyNet checkpoint."
    )
    parser.add_argument("--ensemble", type=str, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--out", type=str, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    info = extract_ensemble_member(args.ensemble, args.index, args.out)
    print(
        f"Extracted member[{info['index']}] (weight={info['weight']:.4f}, "
        f"arch={info['arch']}, d_model={info['d_model']}, "
        f"n_layers={info['n_layers']}, n_heads={info['n_heads']}, "
        f"params={info['params']}, max_abs_diff={info['max_abs_diff']}) -> {info['out_path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
