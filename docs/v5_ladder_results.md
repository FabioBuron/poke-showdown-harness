# Final v5 Neural Ladder Results (`main`)

## 1. Merge, Budget & Colab Shutdown Summary
- **Branch Integration on `main`:**
  - Merged `exp/overnight-goal` into `main` cleanly at [`c4f7db1`](https://github.com/FabioBuron/poke-showdown-harness/commit/c4f7db1) (`git diff c98932b..HEAD -- scripts/benchmark.py` empty).
  - Added `EnsemblePolicyNet` teacher support in [`scripts/pretrain_bc.py`](../scripts/pretrain_bc.py) & [`src/poke_harness/agents/nn_model.py`](../src/poke_harness/agents/nn_model.py) and extraction verification in [`scripts/extract_ensemble_member.py`](../scripts/extract_ensemble_member.py) at [`55058e6`](https://github.com/FabioBuron/poke-showdown-harness/commit/55058e6).
  - Extracted canonical single-model checkpoints from `models/nn_trans_overnight_best.pt`:
    - `models/nn_v5_medium.pt` (`member[0]`, `568,584` params, `max_abs_diff=0.0`)
    - `models/nn_v5_large_base.pt` (`member[1]`, `1,648,234` params, `max_abs_diff=0.0`)
- **Colab Pro L4 Compute Budget:**
  - Starting balance: `141.31 CU`
  - Final settled balance: **`129.67 CU`** (**`11.64 CU` total spent** <= `12.00 CU` hard cap; `1.67 CU` above `128.00 CU` floor)
  - Confirmed Colab state: `No active sessions found on server` (`Active assignments: 0`, `Usage rate: 0.00/hr`)
- **Test Suite & Integrity:**
  - `uv run python -m unittest discover -s tests` -> **`Ran 166 tests in 22.947s — OK`**
  - Protected checkpoints (`nn_medium_sp2.pt`, `nn_trans_tiny.pt`, `nn_trans_medium.pt`, `nn_trans_medium_v2.pt`, `nn_trans_large.pt`, `nn_trans_overnight_best.pt`) and all `4,180` historical DuckDB rows preserved intact; total [`data/benchmark.duckdb`](../data/benchmark.duckdb) grown additively to `5,330` battles / `154,987` turns (`0` fallbacks across all `35,453` new v5 benchmark turns).

---

## 2. Training Summary (`nn_v5_tiny.pt` & `nn_v5_large.pt`)

### `models/nn_v5_tiny.pt` (`EntityTransformerNet` v5 `351`-dim, `d_model=64, n_heads=4, n_layers=1`, SwiGLU + AttnPool + Privileged Critic, `107,336` params)
1. **Multi-Shard KL Distillation (`models/nn_v5_tiny_distill.pt`):**
   - Teacher: `nn:models/nn_trans_overnight_best.pt` (`EnsemblePolicyNet` 3-member v5, `distill_temp=1.10`, `heuristic_mix=0.20`)
   - Collection: `2,500` battles across 8 shards -> `4,481` trajectories / `168,967` transitions (`train=4,033` eps / `154,354` trans, `val=448` eps / `14,613` trans) in `846.4s`
   - 20 CUDA epochs (`116.7s`): **`val_top1_acc=0.9396` (`93.96%`)**, **`val_kl=0.0449`**, `val_entropy=0.4760`, `val_value_loss=0.1964`, `val_loss=0.5301`
2. **Champion-Gauntlet PFSP PPO (`28,000` episodes, 8 shards `c=12`):**
   - Runtime & throughput: `2,193.4s` (`1.31 min / 1k eps`), `215` updates, `15,220/28,000` wins (`54.4%`)
   - Final training metrics: `anchor_wr=82.0%`, `pool_wr=48.0%`, `recent_wr=50.0%`, `kl_ref=0.0845`, `entropy=0.2931 -> 0.2826`, `value_loss=0.1428`

### `models/nn_v5_large.pt` (`EntityTransformerNet` v5 `351`-dim, `d_model=192, n_heads=6, n_layers=3`, SwiGLU + AttnPool + Privileged Critic, `1,648,234` params)
- **Focused Champion-Gauntlet PFSP PPO (`12,000` episodes from `models/nn_v5_large_base.pt`, 8 shards `c=12`):**
  - Runtime & throughput: `1,125.0s` (`1.56 min / 1k eps`), `91` updates, `6,277/12,000` wins (`52.3%`)
  - Final training metrics: `anchor_wr=79.0%`, `pool_wr=46.0%`, `recent_wr=54.0%`, `kl_ref=0.0606`, `entropy=0.3266 -> 0.3406`, `value_loss=0.1599`

---

## 3. Verification Benchmarks & Clean v5 Ensemble Screening

All runs executed via unmodified `scripts/benchmark.py` (`0` fallbacks in every battle).

| Agent | Opponent | Games | Local DuckDB (`data/benchmark.duckdb`) | Colab L4 Screening Run |
| --- | --- | ---: | --- | --- |
| `nn_v5_tiny.pt` | `heuristic` | 200 | **78.5%** (`157/200`, `+1.68`, `3.16 ms`) | **78.5%** (`157/200`, `+1.65`) *(prior 28k run: **83.5%** `167/200`, `+2.01`)* |
| `nn_v5_tiny.pt` | `nn:nn_trans_medium_v2.pt` | 200 | **57.5%** (`115/200`, `+0.26`, `2.96 ms`) | **57.5%** (`115/200`, `+0.46`) |
| `nn_v5_tiny.pt` | `nn:nn_trans_tiny.pt` | 200 | **58.5%** (`117/200`, `+0.35`, `2.9 ms`) | **62.5%** (`125/200`, `+0.61`) |
| `nn_v5_large.pt` | `heuristic` | 200 | **80.0%** (`160/200`, `+1.74`, `5.6 ms`) | **81.0%** (`162/200`, `+1.88`) |
| `nn_v5_large.pt` | `nn:nn_trans_medium_v2.pt` | 200 | **54.5%** (`109/200`, `+0.27`, `5.1 ms`) | **60.0%** (`120/200`, `+0.52`) |
| `nn_v5_ensemble.pt` | `nn:nn_trans_overnight_best.pt` | 150 | **52.0%** (`78/150`, `+0.11`, `9.0 ms`) | **52.67%** (`79/150`, `+0.05`) -> **KEPT** |

---

## 4. Official 9-Agent Bradley-Terry Elo v5 Ladder (`data/elo_tournament_v5_final.json`)

Round-robin tournament at `150` games/pair (`1,200` games per agent, anchor `heuristic = 1500.0`, `1,000` bootstrap replicates). Pairs `1–29` completed on Colab Pro L4; pairs `30–36` completed at `0` extra CU on local Showdown `127.0.0.1:8001` via `scripts/elo_tournament.py` helpers.

Local CPU latency measured with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, `torch.set_num_threads(1)` on `AMD EPYC 7282`:
- `synth300`: 300 turns on `scripts/build_ensemble.py` benchmark state.
- `live20`: 20 live local Showdown battles vs `heuristic` (`0` fallbacks).

| Rank | Agent | Elo | 95% Bootstrap CI | Wins / Games | Overall WR | Avg Margin | Params | Disk Size | CPU Latency (`synth300` / `live20`) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1** | **`nn:nn_v5_tiny.pt`** | **1779.4** | `[1748.7, 1815.7]` | **788.0 / 1200** | **65.7%** | **+1.14** | `107,336` | `442 KB` (`0.43 MB`) | `1.77 ms` med / `2.48 ms` med (`2.57 ms` mean, `3.18 ms` p95) |
| **2** | **`nn:nn_v5_medium.pt`** | **1777.8** | `[1747.0, 1815.9]` | **785.5 / 1200** | **65.5%** | **+1.13** | `568,584` | `2.20 MB` | `2.34 ms` med / `3.38 ms` med (`3.51 ms` mean, `4.44 ms` p95) |
| **3** | `nn:nn_trans_overnight_best.pt` | **1776.6** | `[1744.1, 1810.2]` | 783.5 / 1200 | 65.3% | +1.15 | `3,865,052` | `14.83 MB` | `10.45 ms` med / `10.52 ms` med (`10.97 ms` mean, `14.62 ms` p95) |
| **4** | **`nn:nn_v5_large.pt`** | **1752.5** | `[1722.3, 1788.1]` | 745.0 / 1200 | 62.1% | +0.91 | `1,648,234` | `6.32 MB` | `4.09 ms` med / `4.65 ms` med (`5.06 ms` mean, `5.87 ms` p95) |
| **5** | **`nn:nn_v5_ensemble.pt`** | **1742.9** | `[1712.3, 1778.1]` | 729.5 / 1200 | 60.8% | +0.90 | `2,324,154` | `8.94 MB` | `7.88 ms` med / `8.15 ms` med (`8.35 ms` mean, `10.12 ms` p95) |
| **6** | `nn:nn_trans_medium_v2.pt` | **1714.6** | `[1682.7, 1748.4]` | 683.5 / 1200 | 57.0% | +0.61 | `479,747` | `1.85 MB` | `1.80 ms` med (`1.90 ms` mean, `2.36 ms` p95) |
| **7** | `nn:nn_medium_sp2.pt` | **1607.8** | `[1576.4, 1640.6]` | 514.5 / 1200 | 42.9% | -0.27 | `239,875` | `0.92 MB` | `0.82 ms` med (`0.88 ms` mean, `1.16 ms` p95) |
| **8** | `heuristic` | **1500.0** | `[1500.0, 1500.0]` | 367.5 / 1200 | 30.6% | -1.02 | — | — | — |
| **9** | `random` | **723.8** | `[560.3, 824.6]` | 3.0 / 1200 | 0.2% | -4.54 | — | — | — |

---

## 5. Pairwise Win-Rate Matrix (Row vs Col, 150 Games/Pair)

| Agent | `random` | `heuristic` | `nn_medium_sp2` | `nn_trans_medium_v2` | `nn_v5_tiny` | `nn_v5_medium` | `nn_v5_large` | `nn_trans_overnight_best` | `nn_v5_ensemble` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random` | — | 0.7% | 1.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `heuristic` | 99.3% | — | 33.7% | 22.0% | 15.3% | 16.3% | 22.7% | 17.7% | 18.0% |
| `nn:nn_medium_sp2.pt` | 98.7% | 66.3% | — | 33.3% | 26.3% | 26.7% | 34.0% | 21.7% | 36.0% |
| `nn:nn_trans_medium_v2.pt` | 100.0% | 78.0% | 66.7% | — | 38.7% | 43.7% | 40.0% | 39.0% | 49.7% |
| `nn:nn_v5_tiny.pt` | 100.0% | 84.7% | 73.7% | 61.3% | — | 51.3% | 48.0% | 50.3% | 56.0% |
| `nn:nn_v5_medium.pt` | 100.0% | 83.7% | 73.3% | 56.3% | 48.7% | — | 51.3% | 54.3% | 56.0% |
| `nn:nn_v5_large.pt` | 100.0% | 77.3% | 66.0% | 60.0% | 52.0% | 48.7% | — | 44.0% | 48.7% |
| `nn:nn_trans_overnight_best.pt` | 100.0% | 82.3% | 78.3% | 61.0% | 49.7% | 45.7% | 56.0% | — | 49.3% |
| `nn:nn_v5_ensemble.pt` | 100.0% | 82.0% | 64.0% | 50.3% | 44.0% | 44.0% | 51.3% | 50.7% | — |
