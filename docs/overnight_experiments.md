# Overnight Goal Experiment Journal (`exp/overnight-goal`)

## Objective & Success Criteria
Candidate must outperform current champion `models/nn_trans_medium_v2.pt` (1740.4 Elo; 81% vs `heuristic`) on `gen1randombattle` across **all 5** strict conditions:
1. Direct head-to-head vs `models/nn_trans_medium_v2.pt`: **>= 57.0%** over **300 games**
2. Direct head-to-head vs `models/nn_trans_tiny.pt`: **>= 57.0%** over **300 games**
3. Ceiling vs `heuristic`: **>= 84.0%** over **200 games**
4. Official Elo tournament (`scripts/elo_tournament.py`, >= 150 games/pair, anchor `heuristic=1500`): **>= +45 Elo** above `nn_trans_medium_v2.pt`
5. Local CPU inference latency: **<= 15 ms/turn** (`0` fallbacks)

## Reference Baseline & Compute Budget
- **Reference Champion**: `models/nn_trans_medium_v2.pt` (v3, `233`-dim, 479,747 params, 1740.4 Elo, 81.0% vs `heuristic`)
- **Baseline Single-Shard Throughput**: `7.4 min / 1,000 eps`
- **Colab Runtime**: Colab Pro GPU L4 + High-RAM (`poke-l4-goal`)
- **Budget**:
  - Initial Balance: `162.28 CU`
  - Hard Cap: `50.0 CU` max spend (Target: `40.0 CU`, Balance Floor: `>= 110.0 CU`)
  - Max Wall-Clock: `8h` (Start: `2026-12-10 00:16 CET`)

## Environment & Throughput Notes
- **Colab Pro L4 Specs (`poke-l4-goal`)**: `NVIDIA L4` (`23.7 GB` VRAM / `23034 MiB`), `12` vCPUs, `52 GiB` RAM, burn rate `2.73 CU/hr`.
- **Measured 400-ep Multi-Shard Probes** (`EntityTransformerNet` d128, `privileged_critic`, `selfplay_chunk=16`, `rollout_steps=4096`):
  - Single-shard L4 baseline (v3 reference): `7.40 min / 1,000 eps` (`1.00×`)
  - 4 shards pre-Bundle-1 (`max_concurrent=8`): `72.4s` -> **`3.02 min / 1,000 eps`** (`2.45×`)
  - 6 shards + Bundle 1 (`max_concurrent=8`): `62.5s` -> **`2.60 min / 1,000 eps`** (`2.85×`)
  - 8 shards + Bundle 1 (`max_concurrent=8`): `45.4s` -> **`1.89 min / 1,000 eps`** (`3.92×`)
  - **8 shards + Bundle 1 (`max_concurrent=12`)**: `29.0s` -> **`1.21 min / 1,000 eps`** (**`6.12×`**)

## Experiment Log

| ID | Hypothesis | Concrete Change | Est. CU | Throughput (min/1k eps) | vs `medium_v2` | vs `heuristic` | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| SPEED-01 | Multi-shard Showdown (8 ports) + `_clip01` Python clamping + `inference_mode()` + `lru_cache` beliefs + `max_concurrent=12` saturates 12 vCPUs with near-zero CUDA overhead | `parallel_rollout.py` + Bundle 1 + 8 shards (`8001–8008`) `c12` | 0.96 | 1.21 (`6.12×`) | n/a | n/a | KEEP |
| EXP-01 | v4 324-dim + 19-token Transformer (`d=128, L=2`) + 3-teacher KL distill + Bundle 1 PPO stability (`kl_ref`, Huber/clip, `gamma=0.995`) beats v3 | 2.5k distill (78% vs heur, Epoch 4) + 20k PFSP PPO (`rollout=8192`, `76` upd) | 1.81 | 1.14 (`6.49×`) | 50.0% (75/150); 58.7% vs tiny (88/150) | 77.0% (77/100) | BASELINE (v4 ref; upgrade to v5+d192+4096) |
| EXP-02 | v5 351-dim + SwiGLU + AttnPool + AuxHeads (`d=192, h=6, L=3`) + 4-teacher KL distill (`val_kl=0.0177`) + 25k PPO (`rollout=4096, kl_ref=0.01->0.002, aux=0.2`) improves over v4 | 3k distill (55% vs m2, 73% vs heur, Ep 17) + 25k PFSP PPO (`193` upd, `kl_ref` drifted to `0.728`) | 2.96 | 1.62 (`4.57×`) | 43.3% (65/150); 50.0% vs tiny (75/150) [distill was 55.0%] | 71.0% (71/100) [distill was 73.0%] | REVERT PPO recipe (KEEP distill weights; PPO over-drifted at high KL) |
