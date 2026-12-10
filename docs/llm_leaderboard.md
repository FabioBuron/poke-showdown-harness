# Gen1-Bench Leaderboard Oficial (RL vs LLMs)

- **Última actualización (UTC):** `2026-12-10T23:26:46.368114+00:00`
- **Versión del harness LLM:** `gen1-bench-2.0`
- **Protocolo estándar:** [`benchmarks/protocol.md`](../benchmarks/protocol.md) (`50` partidas por nivel en `gen1randombattle`, ancla Bradley-Terry `heuristic = 1500.0 Elo`)

---

## 1. Leaderboard Global Elo (Bradley-Terry Unificado)

| Rank | Agente | Tipo | Elo | IC 95% | `v1` WR (vs `heuristic`) | `v2` WR (vs `nn_v5_tiny`) | Partidas LLM / Matriz | Margen Medio |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **`nn:nn_v5_tiny.pt`** | RL v5 (107k) | **1779.4** | `[1749.3, 1815.8]` | — | — | 1200 | +1.14 |
| 2 | `nn:nn_v5_medium.pt` | RL | **1777.8** | `[1746.7, 1812.9]` | — | — | 1200 | +1.13 |
| 3 | `nn:nn_trans_overnight_best.pt` | RL | **1776.6** | `[1744.5, 1811.7]` | — | — | 1200 | +1.15 |
| 4 | `nn:nn_v5_large.pt` | RL | **1752.5** | `[1720.6, 1787.9]` | — | — | 1200 | +0.91 |
| 5 | `nn:nn_v5_ensemble.pt` | RL | **1742.9** | `[1710.8, 1777.2]` | — | — | 1200 | +0.90 |
| 6 | `nn:nn_trans_medium_v2.pt` | RL | **1714.6** | `[1684.1, 1747.0]` | — | — | 1200 | +0.61 |
| 7 | `nn:nn_medium_sp2.pt` | RL | **1607.8** | `[1576.2, 1640.9]` | — | — | 1200 | -0.27 |
| 8 | `heuristic` | Heurística (Ancla) | **1500.0** | `[1500.0, 1500.0]` | — | — | 1200 | -1.02 |
| 9 | `nim-nemotron-3.5-super-120b` | LLM (nvidia) | **1314.4** | `[867.9, 1465.7]` | — | 6.0% (3/50) | 50 | -3.12 |
| 10 | `zai-glm-4.5-flash` | LLM (zai) | **1246.9** | `[843.9, 1416.2]` | — | 4.0% (2/50) | 50 | -3.06 |
| 11 | `random` | Aleatorio | **723.8** | `[566.2, 823.5]` | — | — | 1200 | -4.54 |

---

## 2. `Gen1-Bench v1` — Standard Tier (`50` partidas vs `heuristic`, 1500.0 Elo)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit Ratio | Tokens (in / cached / out) | 429 (Fatal / Retry) | Estado |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |
| `nim-nemotron-3-ultra-550b` | `nvidia` | `disabled` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |
| `nim-laguna-xs-2.1` | `nvidia` | `none` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |
| `nim-nemotron-3.5-lightning-30b` | `nvidia` | `disabled` | 0/0 | — | — | — | 0 (0.00%) | n/d | `0 / 0 / 0` | 0 / 0 | Pendiente |

---

## 3. `Gen1-Bench v2` — Frontier / Hard Tier (`50` partidas vs `nn:models/nn_v5_tiny.pt`, 1779.4 Elo)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit Ratio | Tokens (in / cached / out) | 429 (Fatal / Retry) | Estado / Promoción |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 3/50 | **6.0%** | -3.12 | 2331.1 | 0 (0.00%) | n/d | `6,652,992 / 0 / 115,556` | 0 / 0 | Histórico (gen1-bench-1.0) |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 2/50 | **4.0%** | -3.06 | 5052.8 | 0 (0.00%) | n/d | `5,869,452 / 0 / 74,691` | 0 / 0 | Histórico (gen1-bench-1.0) |
