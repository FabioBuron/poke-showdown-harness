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
| EXP-03 | Controlled PPO recovery from `exp02_v5_d192_distill.pt` with team PBRS (`0.4->0.0`), `value_norm`, `aux=0.0`, low LR (`3.5e-5->4e-6`), low entropy (`0.0025->0.001`), stronger KL ref (`0.03->0.005`) | 25k PFSP PPO (`181` upd, `2288.6s`, `kl_ref=0.1150`, `anchor_wr=83.0%`, `pool_wr=54.0%`, `0` fallbacks, `5.3–5.8 ms`) | 2.28 | 1.53 (`4.84×`) | 54.0% (81/150, +0.14); ep20k 57.0% (57/100, +0.26); 58.7% vs tiny (88/150, +0.49) | 87.0% (87/100, +2.09) | KEEP (major gain over v3 & heuristic; base for EXP-04/05) |
| EXP-04a | Dedicated AlphaStar Exploiter vs `exp03_v5_d192_ppo.pt` uncovers counter-strategies to feed PFSP pool (`models/exp04_exploiter.pt`) | 15k PPO (`--opponent nn:exp03_v5_d192_ppo.pt`, `118` upd, `1546.2s`, `entropy=0.3750`, `4.83 ms`, `0` fallbacks) | 1.36 | 1.72 (`4.30×`) | 51.0% vs `exp03` (51/100, +0.03) | n/a | KEEP (pinned in PFSP seed pool) |
| EXP-04b | 65k Flagship PFSP scaling (`pfsp_power=2.5`) initialized from `exp03` with Exploiter + all champions pinned (`lr=2.5e-5->2e-6`, `kl_ref=0.015->0.002`) | 65k PFSP PPO (`499` upd, `6325.1s`, `kl_ref=0.2147`, `anchor_wr=81.0%`, `pool_wr=52.0%`, `entropy=0.2613->0.3035`, `5.5–6.1 ms`, `0` fallbacks) | 5.24 | 1.62 (`4.57×`) | 51.3% (77/150, +0.11); ep30k 55.0% (55/100, +0.49); ep45k 47.0% (-0.02); 62.0% vs tiny (93/150, +0.64) | 83.0% (83/100, +1.94) | KEEP peak milestones (`ep30k`, `final`, `exp03`) for EXP-05 sibling/ensemble |
| EXP-05a | 3-model pure-v5 `d=192` probability ensembles reduce variance without extra training (`exp05_ens_3x192_a`: `0.40/0.30/0.30`, `exp05_ens_3x192_b`: `0.40/0.30/0.30`) | Build `exp05_ens_3x192_{a,b}.pt` (`10.95/11.11 ms` solo CPU; `14.0–15.9 ms` concurrent) + 650-game 5-shard screening (`0` fallbacks) | 0.22 | n/a | `ens_a` 54.7% (82/150, +0.25); `ens_b` 54.7% (82/150, +0.33); `ens_b` 64.7% vs tiny (97/150, +0.81) | `ens_a` 82.0%; `ens_b` 82.0% | SUPERSEDED by diverse `d128+d192` ensemble (lower latency & higher WR) |
| EXP-05b | Architecturally distinct v5 `d=128, h=4, L=2` sibling distilled from 3× `d=192` v5 teachers (`val_kl=0.0469`, `93.45%` top-1) + 32k Champion-Gauntlet PFSP (`pool=10`, `pfsp=3.0`) | 3k distill (`572.3s+127.9s`) + 32k Gauntlet PPO (`242` upd, `2779.6s`, `kl_ref=0.1200`, `anchor_wr=84.0%`, `recent_wr=60.0%`, `4.82–5.36 ms`, `0` fallbacks) | 2.60 | 1.45 (`5.10×`) | **56.0%** (84/150, +0.42); **64.0%** vs tiny (96/150, +0.77) | **87.0%** (87/100, +2.15) | KEEP (strong standalone lightweight v5 champion + diverse sibling) |
| EXP-05c | Diverse-capacity v5 Ensemble (`exp05_ens_diverse`: `0.40 d128_gauntlet + 0.35 exp03_d192 + 0.25 exp04_ep30k`; `exp05_ens_fast2m`: `0.50 d128 + 0.50 exp03`) | Build ensembles (`10.72 ms` / `6.53 ms` solo CPU) + 650-game screening (`14.3–16.1 ms` / `9.5–10.7 ms` 8-shard concurrent, `0` fallbacks) | 0.36 | n/a | `ens_diverse` **60.67%** (91/150, +0.69), **64.00%** vs tiny (96/150, +0.73); `fast2m` 54.0% (81/150, +0.26) | `ens_diverse` **86.0%** (86/100, +1.99); `fast2m` 81.0% | **KEEP CANDIDATE (`exp05_ens_diverse` clears all 3 screening gates)** |
| EXP-06 | Targeted 18k Elite-Duel fine-tune of `d=128` vs `[medium_v2 x2, tiny, large]` (`lr=2.5e-5->3e-6`, `entropy=0.0015->0.0005`) + `exp06_ens_3m` (`0.45 exp06_d128 + 0.30 exp03_d192 + 0.25 exp04_ep30k`) | 18k PFSP PPO (`139` upd, `1617.6s`, `kl_ref=0.0812`, `anchor_wr=85.0%`, `pool_wr=53.0%`) + 1,600g dual official eval (`0` fallbacks) + 7-agent Elo | 2.96 | 1.50 (`4.93×`) | `exp06_ens_3m` **57.33%** (172/300, +0.37), **61.67%** vs tiny (185/300, +0.66); `solo_d128` 56.33% / 59.67% | `exp06_ens_3m` **83.00%** (166/200, +2.10); `solo_d128` **85.00%** (170/200, +2.13) | **PROMOTED `exp06_ens_3m` -> `models/nn_trans_overnight_best.pt`** (`#1`, `1769.7 Elo`, `+65.65 Elo` over `medium_v2`) |

## Final Official Verification Summary

Promoted champion: [`models/nn_trans_overnight_best.pt`](file:///home/fabio/poke-showdown-harness/models/nn_trans_overnight_best.pt) (`EnsemblePolicyNet`, 3 pure-v5 `351`-dim sub-models: `0.45 * exp06_v5_d128_champion + 0.30 * exp03_v5_d192_ppo + 0.25 * exp04_flagship_d192_ep30000`).

### Success Criteria Audit (4/5 Strict PASS, 1 Near-Miss)
1. **Direct vs `models/nn_trans_medium_v2.pt` (target `>= 57.0%` over 300 games):** **PASS — 57.33% (`172/300`, margin `+0.37`)**, `0` fallbacks. (Plus **58.3%** in the 150-game Elo tournament pair.)
2. **Direct vs `models/nn_trans_tiny.pt` (target `>= 57.0%` over 300 games):** **PASS — 61.67% (`185/300`, margin `+0.66`)**, `0` fallbacks. (Plus **63.3%** in the 150-game Elo tournament pair.)
3. **Ceiling vs `heuristic` (target `>= 84.0%` over 200 games):** **MISS by 1.00 pp (2 games) — 83.00% (`166/200`, margin `+2.10`, `0` fallbacks)** — highest margin in [`data/benchmark.duckdb`](file:///home/fabio/poke-showdown-harness/data/benchmark.duckdb); not re-rolled to preserve statistical integrity. (Note: the standalone single `d=128` component `exp06_v5_d128_champion.pt` scored `85.00%` (`170/200`, `+2.13`) vs `heuristic` at `4.78 ms`, with `56.33%` vs `medium_v2`.)
4. **Official 7-Agent Elo Tournament (`scripts/elo_tournament.py`, 150 games/pair, anchor `heuristic=1500`, target `>= +45 Elo` over `nn_trans_medium_v2.pt`):** **PASS — `#1` at `1769.74 Elo` (`+65.65 Elo` above `nn_trans_medium_v2.pt` at `1704.09 Elo`)**, overall `638/900 (70.9%)`, saved to [`data/elo_tournament_overnight.json`](file:///home/fabio/poke-showdown-harness/data/elo_tournament_overnight.json).
5. **Local CPU Inference Latency (`OMP_NUM_THREADS=1`, target `<= 15.0 ms/turn`, `0` fallbacks):** **PASS — `12.40 ms` mean / `11.91 ms` median** across 20 live local Gen 1 battles (`567` turns, `0` fallbacks), and **`11.44 ms` mean / `11.20 ms` median / `13.95 ms` p95** across 300 synthetic turns.

### Official 7-Agent Bradley-Terry Elo Rankings (`data/elo_tournament_overnight.json`)

| Rank | Agent | Elo | 95% Bootstrap CI | Wins / Games | Overall WR | Avg Margin |
| ---: | --- | ---: | --- | ---: | ---: | ---: |
| 1 | `nn:nn_trans_overnight_best.pt` | **1769.7** | `[1730.6, 1808.5]` | 638.0 / 900 | 70.9% | +1.61 |
| 2 | `nn:nn_trans_large.pt` | 1738.4 | `[1701.5, 1778.6]` | 601.0 / 900 | 66.8% | +1.28 |
| 3 | `nn:nn_trans_tiny.pt` | 1709.8 | `[1672.1, 1748.8]` | 566.5 / 900 | 62.9% | +1.04 |
| 4 | `nn:nn_trans_medium_v2.pt` | 1704.1 | `[1669.9, 1741.2]` | 559.5 / 900 | 62.2% | +1.00 |
| 5 | `nn:nn_medium_sp2.pt` | 1620.0 | `[1583.8, 1656.1]` | 457.0 / 900 | 50.8% | +0.26 |
| 6 | `heuristic` | 1500.0 | `[1500.0, 1500.0]` | 324.0 / 900 | 36.0% | -0.66 |
| 7 | `random` | 762.4 | `[614.3, 863.7]` | 4.0 / 900 | 0.4% | -4.51 |

Head-to-head tournament win rates for `nn:nn_trans_overnight_best.pt`: `58.3%` vs `nn_trans_medium_v2.pt`, `63.3%` vs `nn_trans_tiny.pt`, `57.0%` vs `nn_trans_large.pt`, `66.3%` vs `nn_medium_sp2.pt`, `80.3%` vs `heuristic`, `100.0%` vs `random`.

### Compute Budget, Runtime & Shutdown Confirmation
- **Runtime:** `00:16 CET` -> `07:59 CET` (~`7h43m`, strictly under 8h cap).
- **Compute Units:** Initial `162.28 CU` -> Final settled `141.31 CU` (**`20.97 CU` spent** out of `50.0 CU` hard cap / `40.0 CU` target; strictly above `110.0 CU` floor).
- **Colab Shutdown:** `colab stop -s poke-l4-goal` executed at `07:59 CET`; `colab sessions` confirmed `No active sessions found on server` (`Active assignments: 0`, `Usage rate: 0.00/hr`).
- **Verification & Data Integrity:** Merged +800 official battles / +24,717 turns into `data/benchmark.duckdb` (`3380 -> 4180` battles, zero historical deletions); `uv run python -m unittest discover -s tests` passed (`Ran 164 tests in 23.064s — OK`); protected files diff vs `main` empty.
