# PokeBench — LLM & RL Benchmark for Pokémon Gen 1 Random Battles

**PokeBench** evalúa toma de decisiones tácticas bajo información imperfecta en `gen1randombattle` sobre Pokémon Showdown en dos niveles estandarizados de `50` partidas: **`PokeBench v1`** (frente a `heuristic`, `1500.0 Elo`) y **`PokeBench v2`** (frente a **`PokeBench-Ref`**, `107k params · 442 KB`).

Bajo paridad estricta Fair Play (`gen1-bench-2.0`), **`PokeBench-Ref`** alcanza **`1790.0 Elo`** (`3.0 ms/turno` en CPU local, **`$0.00`** de API) y supera con un **`90–94 %`** a los mejores LLMs evaluados (`1528.6 Elo` el líder `nim-minimax-m3.1-flash`, único LLM por encima de `heuristic`).

---

## Leaderboard Oficial PokeBench

Ranking Bradley-Terry unificado (`gen1-bench-2.0`, ancla `heuristic = 1500.0`) consolidado sin duplicados históricos (`gen1-bench-1.0` archivado en DuckDB). Tablas completas por tier en **[`docs/llm_leaderboard.md`](docs/llm_leaderboard.md)** y tarifas estándar en **[`benchmarks/pricing.json`](benchmarks/pricing.json)**.

| Rank | Modelo | Thinking | Elo (`IC 95%`) | `v1` WR (vs `heuristic`) | `v2` WR (vs `PokeBench-Ref`) | Latencia ms/turno | Cache Hit | Coste API est. / 100p |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`PokeBench-Ref`** *(107k · 442 KB)* | `—` | **1790.0** `[1760.0, 1821.8]` | — | — | **3.0** | n/d | **$0.00** *(CPU local)* |
| 2 | `nim-minimax-m3.1-flash` | `enabled` | **1528.6** `[1456.1, 1596.9]` | **62.0%** (`31/50`) | **10.0%** (`5/50`) | 13,558.8 | 55.7% | **$1.32** |
| 3 | `heuristic` *(Ancla)* | `—` | **1500.0** `[1500.0, 1500.0]` | — | — | — | n/d | — |
| 4 | `zai-glm-4.5-flash` | `disabled` | **1465.4** `[1384.7, 1538.8]` | **50.0%** (`25/50`) | **8.0%** (`4/50`) | 9,901.7 | **61.6%** | **$1.59** |
| 5 | `nim-nemotron-3-ultra-550b` | `disabled` | **1444.5** `[1337.8, 1541.5]` | **42.0%** (`21/50`) | — | 11,804.1 | 0.3% | **$8.61** |
| 6 | `nim-laguna-xs-2.1` | `none` | **1401.1** `[1282.9, 1500.0]` | **36.0%** (`18/50`) | — | **2,718.4** | 59.0% | **$0.63** |
| 7 | `nim-nemotron-3.5-lightning-30b` | `disabled` | **1337.8** `[1216.2, 1430.3]` | **28.0%** (`14/50`) | — | 4,104.6 | 25.3% | **$0.86** |
| 8 | `nim-nemotron-3.5-super-120b` | `disabled` | **1334.8** `[1228.7, 1424.3]` | **28.0%** (`14/50`) | **6.0%** (`3/50`) | 9,129.0 | 0.1% | **$2.84** |
| 9 | `random` | `—` | **728.2** `[569.0, 827.1]` | — | — | — | n/d | — |

---

## Gráficas de Rendimiento y Eficiencia

![PokeBench Official Elo Leaderboard](docs/charts/elo_leaderboard.png)
*Solo `nim-minimax-m3.1-flash` (`thinking: enabled`) logra superar el ancla heurística (`1500.0`), quedando aún a `261` puntos Elo de `PokeBench-Ref`.*

![PokeBench Cost-Efficiency Frontier](docs/charts/efficiency_cost_elo.png)
*A tarifa comercial estándar de API, `PokeBench-Ref` domina la frontera de Pareto (`$0.00` en CPU local frente a `$0.63–$8.61` por cada 100 partidas en LLMs).*

![PokeBench Tokens and Latency Breakdown](docs/charts/tokens_and_latency.png)
*El Prompt Caching recorta entre el `55 %` y el `62 %` del tráfico de entrada en los proveedores que lo soportan, mientras `PokeBench-Ref` decide `~900–4,500×` más rápido al operar sobre tensores numéricos.*

---

## Evaluar un Modelo en PokeBench (Quickstart)

1. **Levanta Showdown local y configura tus credenciales en `.env`** (nunca subas `.env` a git):
   ```bash
   docker compose up -d
   # .env: NVIDIA_API_KEY=... / ZAI_API_KEY=... / OPENROUTER_API_KEY=... / ANTHROPIC_API_KEY=...
   ```
2. **Añade tu modelo en [`benchmarks/llm_suite.json`](benchmarks/llm_suite.json)** (y su tarifa en [`benchmarks/pricing.json`](benchmarks/pricing.json) si deseas normalización de coste).
3. **Lanza la evaluación reanudable y regenera las gráficas:**
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/run_llm_suite.py --only <tu-modelo-id>
   uv run python scripts/generate_charts.py
   ```

---

## Jugar en Vivo con `PokeBench-Ref` (`scripts/play_live.py`)

Configura `SHOWDOWN_USERNAME` y `SHOWDOWN_PASSWORD` en `.env` para conectar [`models/nn_v5_tiny.pt`](models/nn_v5_tiny.pt) al servidor oficial `play.pokemonshowdown.com` (usa una IP residencial o Tailscale Exit Node si ejecutas desde un servidor cloud):

```bash
# Modo aceptar retos (solo usuarios autorizados)
uv run python scripts/play_live.py --agent nn:models/nn_v5_tiny.pt --mode challenge --allow-users TuUsuario --games 0

# Modo ladder oficial (gen1randombattle)
uv run python scripts/play_live.py --agent nn:models/nn_v5_tiny.pt --mode ladder --games 5 --cooldown 8.0
```

---

## Fair Play y Documentación

- **Cero fugas de estado oculto:** el agente LLM nunca accede a `opp_battle`, sets ocultos ni estados futuros.
- **Tooltip público `/randbats`:** pool legal de `gen1_randbats_priors.json` descontando movimientos revelados + amenazas Bayesianas (`Sleep`, `Para`, `Explosion`, `Recovery`, `Freeze`).
- **Calculadora determinista Gen 1 (`gen1_physics.py`):** daño esperado `%` HP, `OHKO`/`2HKO`, multiplicador de tipos, crítico `BaseSpeed / 512` y velocidades efectivas (`0.25x` parálisis).
- **Contexto táctico limpio:** `recent_history` de 4 turnos, cláusulas explícitas (`sleep_clause_active`, `freeze_clause_active`, `opp_must_recharge`), matchups de banca (`bench_is_safe_pivot`) y razonamiento `reasoning -> action_id` sobre prefijo cacheable de `2,904` tokens.

**Referencias:** [`benchmarks/protocol.md`](benchmarks/protocol.md) · [`benchmarks/pricing.json`](benchmarks/pricing.json) · [`docs/llm_leaderboard.md`](docs/llm_leaderboard.md) · [Histórico de calibración RL (`v1 → v5`)](docs/v5_ladder_results.md)

```bash
uv run python -m unittest discover -s tests -v
```
