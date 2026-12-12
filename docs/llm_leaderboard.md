# PokeBench — Leaderboard Oficial (Pokémon Gen 1 Random Battles)

- **Última actualización (UTC):** `2026-12-12T00:49:23.497568+00:00`
- **Harness oficial:** `gen1-bench-2.0` (evaluaciones históricas `gen1-bench-1.0` archivadas en DuckDB y excluidas del ranking)
- **Protocolo y tarifas:** [`benchmarks/protocol.md`](../benchmarks/protocol.md) · [`benchmarks/pricing.json`](../benchmarks/pricing.json) · [Histórico RL v1→v5](v5_ladder_results.md)

---

## 1. Leaderboard Oficial PokeBench (Elo Bradley-Terry Unificado)

| Rank | Agente | Tipo | Thinking | Elo | IC 95% | `v1` WR (vs `heuristic`) | `v2` WR (vs `PokeBench-Ref`) | Latencia (ms/turno) | Cache Hit | Coste API est. / 100p | Margen |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`PokeBench-Ref`** | Calibration Agent (107k · 442 KB) | `—` | **1790.0** | `[1760.0, 1821.8]` | — | — | 3.0 | n/d | **$0.00** | +1.14 |
| 2 | `nim-minimax-m3.1-flash` | LLM (nvidia) | `enabled` | **1528.6** | `[1456.1, 1596.9]` | 62.0% (31/50) | 10.0% (5/50) | 13558.8 | 55.7% | **$1.32** | -0.81 |
| 3 | `heuristic` | Heuristic (Anchor) | `—` | **1500.0** | `[1500.0, 1500.0]` | — | — | — | n/d | — | -1.02 |
| 4 | `zai-glm-4.5-flash` | LLM (zai) | `disabled` | **1465.4** | `[1384.7, 1538.8]` | 50.0% (25/50) | 8.0% (4/50) | 9901.7 | 61.6% | **$1.59** | -1.45 |
| 5 | `nim-nemotron-3-ultra-550b` | LLM (nvidia) | `disabled` | **1444.5** | `[1337.8, 1541.5]` | 42.0% (21/50) | — | 11804.1 | 0.3% | **$8.61** | -0.66 |
| 6 | `nim-laguna-xs-2.1` | LLM (nvidia) | `none` | **1401.1** | `[1282.9, 1500.0]` | 36.0% (18/50) | — | 2718.4 | 59.0% | **$0.63** | -0.72 |
| 7 | `nim-nemotron-3.5-lightning-30b` | LLM (nvidia) | `disabled` | **1337.8** | `[1216.2, 1430.3]` | 28.0% (14/50) | — | 4104.6 | 25.3% | **$0.86** | -1.38 |
| 8 | `nim-nemotron-3.5-super-120b` | LLM (nvidia) | `disabled` | **1334.8** | `[1228.7, 1424.3]` | 28.0% (14/50) | 6.0% (3/50) | 9129.0 | 0.1% | **$2.84** | -2.09 |
| 9 | `random` | Random Baseline | `—` | **728.2** | `[569.0, 827.1]` | — | — | — | n/d | — | -4.54 |

---

## 2. `PokeBench v1` — Standard Tier (`50` partidas vs `heuristic`, 1500.0 Elo)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit | Coste est. / 100p | 429 (Fatal / Retry) | Estado |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 31/50 | **62.0%** | +0.76 | 13807.6 | 0 (0.00%) | 58.2% | $1.24 | 0 / 1058 | Evaluado |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 25/50 | **50.0%** | -0.24 | 11649.0 | 0 (0.00%) | 62.0% | $1.43 | 0 / 63 | Evaluado |
| `nim-nemotron-3-ultra-550b` | `nvidia` | `disabled` | 21/50 | **42.0%** | -0.66 | 11804.1 | 0 (0.00%) | 0.3% | $8.61 | 0 / 668 | Evaluado |
| `nim-laguna-xs-2.1` | `nvidia` | `none` | 18/50 | **36.0%** | -0.72 | 2718.4 | 0 (0.00%) | 59.0% | $0.63 | 0 / 0 | Evaluado |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 14/50 | **28.0%** | -0.92 | 8669.0 | 0 (0.00%) | 0.1% | $2.68 | 0 / 722 | Evaluado |
| `nim-nemotron-3.5-lightning-30b` | `nvidia` | `disabled` | 14/50 | **28.0%** | -1.38 | 4104.6 | 0 (0.00%) | 25.3% | $0.86 | 0 / 54 | Evaluado |

---

## 3. `PokeBench v2` — Hard Tier (`50` partidas vs `PokeBench-Ref`, 107k params · 442 KB)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit | Coste est. / 100p | 429 (Fatal / Retry) | Estado / Promoción |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 5/50 | **10.0%** | -2.38 | 13326.0 | 0 (0.00%) | 53.2% | $1.39 | 0 / 1105 | Promocionado (v1 >= 50%) |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 4/50 | **8.0%** | -2.66 | 8539.6 | 1 (0.06%) | 61.2% | $1.74 | 1 / 41 | Promocionado (v1 >= 50%) |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 3/50 | **6.0%** | -3.26 | 9532.4 | 0 (0.00%) | 0.0% | $3.00 | 0 / 768 | Evaluado (gen1-bench-2.0) |
