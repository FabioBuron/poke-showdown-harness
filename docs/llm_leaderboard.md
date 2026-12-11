# Gen1-Bench Leaderboard Oficial (RL vs LLMs)

- **Última actualización (UTC):** `2026-12-11T23:24:04.196151+00:00`
- **Versión del harness LLM:** `gen1-bench-2.0`
- **Protocolo estándar:** [`benchmarks/protocol.md`](../benchmarks/protocol.md) (`50` partidas por nivel en `gen1randombattle`, ancla Bradley-Terry `heuristic = 1500.0 Elo`)

---

## 1. Leaderboard Global Elo (Bradley-Terry Unificado)

| Rank | Agente | Tipo | Elo | IC 95% | `v1` WR (vs `heuristic`) | `v2` WR (vs `nn_v5_tiny`) | Partidas LLM / Matriz | Margen Medio |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **`nn:nn_v5_tiny.pt`** | RL v5 (107k) | **1792.0** | `[1764.8, 1823.6]` | — | — | 1200 | +1.14 |
| 2 | `nn:nn_v5_medium.pt` | RL | **1785.4** | `[1754.9, 1818.5]` | — | — | 1200 | +1.13 |
| 3 | `nn:nn_trans_overnight_best.pt` | RL | **1784.2** | `[1755.4, 1820.2]` | — | — | 1200 | +1.15 |
| 4 | `nn:nn_v5_large.pt` | RL | **1760.0** | `[1729.1, 1794.9]` | — | — | 1200 | +0.91 |
| 5 | `nn:nn_v5_ensemble.pt` | RL | **1750.4** | `[1719.1, 1784.7]` | — | — | 1200 | +0.90 |
| 6 | `nn:nn_trans_medium_v2.pt` | RL | **1722.0** | `[1691.3, 1754.6]` | — | — | 1200 | +0.61 |
| 7 | `nn:nn_medium_sp2.pt` | RL | **1614.8** | `[1583.8, 1648.5]` | — | — | 1200 | -0.27 |
| 8 | `nim-minimax-m3.1-flash` | LLM (nvidia) | **1529.3** | `[1458.1, 1599.2]` | 62.0% (31/50) | 10.0% (5/50) | 100 | -0.81 |
| 9 | `heuristic` | Heurística (Ancla) | **1500.0** | `[1500.0, 1500.0]` | — | — | 1200 | -1.02 |
| 10 | `zai-glm-4.5-flash` | LLM (zai) | **1446.8** | `[1359.3, 1516.8]` | 50.0% (25/50) | 4.0% (2/50) | 100 | -1.65 |
| 11 | `nim-nemotron-3-ultra-550b` | LLM (nvidia) | **1444.5** | `[1337.8, 1541.5]` | 42.0% (21/50) | — | 50 | -0.66 |
| 12 | `nim-laguna-xs-2.1` | LLM (nvidia) | **1401.1** | `[1302.2, 1500.0]` | 36.0% (18/50) | — | 50 | -0.72 |
| 13 | `zai-glm-4.5-flash-h2` | LLM (zai) | **1377.3** | `[1140.1, 1508.7]` | — | 8.0% (4/50) | 50 | -2.66 |
| 14 | `nim-nemotron-3.5-lightning-30b` | LLM (nvidia) | **1337.8** | `[1216.2, 1430.3]` | 28.0% (14/50) | — | 50 | -1.38 |
| 15 | `nim-nemotron-3.5-super-120b` | LLM (nvidia) | **1335.3** | `[1227.1, 1420.5]` | 28.0% (14/50) | 6.0% (3/50) | 100 | -2.02 |
| 16 | `nim-nemotron-3.5-super-120b-h2` | LLM (nvidia) | **1327.0** | `[876.0, 1477.6]` | — | 6.0% (3/50) | 50 | -3.26 |
| 17 | `random` | Aleatorio | **729.0** | `[568.8, 826.7]` | — | — | 1200 | -4.54 |

---

## 2. `Gen1-Bench v1` — Standard Tier (`50` partidas vs `heuristic`, 1500.0 Elo)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit Ratio | Tokens (in / cached / out) | 429 (Fatal / Retry) | Estado |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 31/50 | **62.0%** | +0.76 | 13807.6 | 0 (0.00%) | 58.2% | `7,326,551 / 4,266,757 / 165,347` | 0 / 1058 | Evaluado |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 25/50 | **50.0%** | -0.24 | 11649.0 | 0 (0.00%) | 62.0% | `6,072,665 / 3,763,200 / 128,324` | 0 / 63 | Evaluado |
| `nim-nemotron-3-ultra-550b` | `nvidia` | `disabled` | 21/50 | **42.0%** | -0.66 | 11804.1 | 0 (0.00%) | 0.3% | `7,557,223 / 21,920 / 242,472` | 0 / 668 | Evaluado |
| `nim-laguna-xs-2.1` | `nvidia` | `none` | 18/50 | **36.0%** | -0.72 | 2718.4 | 0 (0.00%) | 59.0% | `7,047,972 / 2,442,384 / 144,016` | 0 / 0 | Evaluado |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 14/50 | **28.0%** | -0.92 | 8669.0 | 0 (0.00%) | 0.1% | `8,288,179 / 8,672 / 192,969` | 0 / 722 | Evaluado |
| `nim-nemotron-3.5-lightning-30b` | `nvidia` | `disabled` | 14/50 | **28.0%** | -1.38 | 4104.6 | 0 (0.00%) | 25.3% | `7,159,144 / 1,812,096 / 333,296` | 0 / 54 | Evaluado |

---

## 3. `Gen1-Bench v2` — Frontier / Hard Tier (`50` partidas vs `nn:models/nn_v5_tiny.pt`, 1779.4 Elo)

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit Ratio | Tokens (in / cached / out) | 429 (Fatal / Retry) | Estado / Promoción |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 5/50 | **10.0%** | -2.38 | 13326.0 | 0 (0.00%) | 53.2% | `7,528,357 / 4,001,749 / 175,494` | 0 / 1105 | Promocionado (v1 >= 50%) |
| `zai-glm-4.5-flash-h2` | `zai` | `disabled` | 4/50 | **8.0%** | -2.66 | 8539.6 | 1 (0.06%) | 61.2% | `7,300,144 / 4,469,211 / 155,185` | 1 / 41 | Evaluado |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 3/50 | **6.0%** | -3.12 | 2331.1 | 0 (0.00%) | n/d | `6,652,992 / 0 / 115,556` | 0 / 0 | Histórico (gen1-bench-1.0) |
| `nim-nemotron-3.5-super-120b-h2` | `nvidia` | `disabled` | 3/50 | **6.0%** | -3.26 | 9532.4 | 0 (0.00%) | 0.0% | `9,291,206 / 4,336 / 213,693` | 0 / 768 | Evaluado |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 2/50 | **4.0%** | -3.06 | 5052.8 | 0 (0.00%) | n/d | `5,869,452 / 0 / 74,691` | 0 / 0 | Promocionado (v1 >= 50%) |
