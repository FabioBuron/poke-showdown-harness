# poke-showdown-harness — Gen1-Bench (RL vs LLMs) & Bot en Vivo

**Benchmark competitivo reproducible de Generación 1 (`gen1randombattle`) sobre Pokémon Showdown + cliente oficial para ladder y retos humanos.**

> **Tesis central:** Un Transformer neuronal especializado de solo **`107,336` parámetros (`442 KB`)** — [`models/nn_v5_tiny.pt`](models/nn_v5_tiny.pt) — alcanza **`1779.4 Elo`** en torneo Bradley-Terry (`2.5–3.1 ms/turno` en CPU local, `0` fallbacks) y derrota con un **`94–96 %` (`95 %` acumulado, `95/100`)** a LLMs fronterizos de cientos de miles de millones de parámetros bajo **paridad estricto Fair Play**, siendo además **`~1,000–2,000×` más rápido** y **gratis en inferencia local**.

---

## Leaderboard Oficial (`Gen1-Bench v1` y `Gen1-Bench v2`)

Consulta siempre los resultados completos y el ranking Elo Bradley-Terry unificado (`heuristic = 1500.0`) en:
- **[`docs/llm_leaderboard.md`](docs/llm_leaderboard.md)** — Leaderboard Global Elo unificado + tablas completas de `v1` y `v2`
- **[`benchmarks/protocol.md`](benchmarks/protocol.md)** — Protocolo oficial (`50` partidas por tier, promoción automática `>= 50 %`, garantías Fair Play `gen1-bench-2.0`)

### `Gen1-Bench v1` — Standard Tier (`50` partidas vs `heuristic`, 1500.0 Elo)

Nivel obligatorio para todo LLM: mide lectura básica de tabla de tipos Gen 1, cláusulas, gestión de estado y cambios frente a `SimpleHeuristicsPlayer`. Quien alcance **`>= 50.0 %`** promociona automáticamente a `v2`.

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Estado |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |
| `nim-nemotron-3-ultra-550b` | `nvidia` | `disabled` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |
| `nim-minimax-m3.1-flash` | `nvidia` | `enabled` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |
| `nim-laguna-xs-2.1` | `nvidia` | `none` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |
| `nim-nemotron-3.5-lightning-30b` | `nvidia` | `disabled` | 0/0 | *En ejecución nocturna* | — | — | Pendiente |

### `Gen1-Bench v2` — Frontier / Hard Tier (`50` partidas vs `nn:models/nn_v5_tiny.pt`, 1779.4 Elo)

Prueba de fuego contra el campeón RL `nn_v5_tiny.pt` (`107k` params, `442 KB`).

| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Notas |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nim-nemotron-3.5-super-120b` | `nvidia` | `disabled` | 3/50 | **6.0%** | -3.12 | 2331.1 | 0 (0.00%) | Baseline `gen1-bench-1.0` |
| `zai-glm-4.5-flash` | `zai` | `disabled` | 2/50 | **4.0%** | -3.06 | 5052.8 | 0 (0.00%) | Baseline `gen1-bench-1.0` |

> **Paridad Fair Play (`gen1-bench-2.0`):** Todos los LLMs evaluados reciben **exclusivamente información pública**, sin acceso alguno a `opp_battle` ni sets ocultos, pero con paridad informativa frente a `nn_v5_tiny.pt`: razonamiento previo (`reasoning -> action_id`), calculador de daño esperado Gen 1 (`%` HP, `OHKO`/`2HKO`, multiplicador de tipo, crítico `BaseSpeed / 512`), velocidades efectivas (`0.25x` parálisis), historial corto de 4 turnos + cláusulas (`sleep_clause_active`, `freeze_clause_active`, `opp_must_recharge`), pool oficial `/randbats` con probabilidades Bayesianas de amenaza y métricas de cambio seguro en banca (`bench_is_safe_pivot`), sobre un prefijo estático cacheable de **`2,904` tokens**.

---

## Quickstart A — Evaluar tu Propio LLM

1. **Levanta Pokémon Showdown local** en el puerto `8001` (o el que configures con `SHOWDOWN_PORT`):

```bash
docker compose up -d
```

2. **Configura tus API keys en `.env`** (cubierto por `.gitignore`, nunca se imprime ni commitea):

```env
NVIDIA_API_KEY=nvapi-...
ZAI_API_KEY=...
OPENROUTER_API_KEY=...
# O bien OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
```

3. **Declara tu modelo en [`benchmarks/llm_suite.json`](benchmarks/llm_suite.json)** (puedes partir de la plantilla `frontier-template-claude-sonnet` desactivada por defecto) y lánzalo con `--only`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/run_llm_suite.py --only <tu-modelo-id>
```

Opciones útiles del runner reanudable ([`scripts/run_llm_suite.py`](scripts/run_llm_suite.py)):
- `--tier {auto,v1,v2,both}` (`auto` corre `v1` y promociona a `v2` solo si `WR v1 >= 50.0 %`)
- `--games 50` (detecta automáticamente en `data/benchmark.duckdb` cuántas partidas faltan y jamás repite las ya completadas)
- `--leaderboard-only` (recalcula Elo Bradley-Terry unificado en [`docs/llm_leaderboard.md`](docs/llm_leaderboard.md) sin jugar nuevas partidas)

---

## Quickstart B — Jugar en Vivo en `play.pokemonshowdown.com`

Cualquier agente RL o heurístico del repositorio puede jugar batallas reales frente a humanos o en el ladder oficial mediante [`scripts/play_live.py`](scripts/play_live.py).

1. **Configura tus credenciales en `.env`:**

```env
SHOWDOWN_USERNAME=TuBotShowdown
SHOWDOWN_PASSWORD=TuPassword
```

2. **Modo `challenge` (aceptar retos de usuarios autorizados, sin coste continuo de ladder):**

```bash
uv run python scripts/play_live.py \
  --agent nn:models/nn_v5_tiny.pt \
  --mode challenge \
  --allow-users TuUsuario,Amigo1 \
  --games 0
```

3. **Modo `ladder` oficial (`gen1randombattle`):**

```bash
uv run python scripts/play_live.py \
  --agent nn:models/nn_v5_tiny.pt \
  --mode ladder \
  --games 5 \
  --cooldown 8.0
```

> **Nota sobre IP residencial / Tailscale Exit Node:** Pokémon Showdown oficial (`play.pokemonshowdown.com`) suele bloquear o limitar el acceso desde rangos de IP de servidores/datacenter cloud. Si ejecutas el bot desde una VM o servidor remoto, enruta el tráfico saliente a través de tu IP residencial (por ejemplo, usando **Tailscale Exit Node** en casa) antes de conectar en modo `ladder` o `challenge`. Los resultados y enlaces a replays (`replay_url`) se registran automáticamente en `data/live_battles.jsonl`.

---

## Evolución del Agente RL (`v1 → v5`)

| Generación | Arquitectura / Algoritmo | Params / Tamaño | Elo (`heuristic = 1500`) | WR vs `heuristic` | Documentación |
| --- | --- | --- | ---: | ---: | --- |
| `v1–v2` | MLP / Slot-MLP (`nn_medium_sp2.pt`) | `239k` / `0.92 MB` | `1607.8` | `66.3%` | [`docs/overnight_experiments.md`](docs/overnight_experiments.md) |
| `v3` | `EntityTransformerNet` (`nn_trans_medium_v2.pt`, `233`-dim) | `479k` / `1.85 MB` | `1714.6` | `78.0%`–`81.0%` | [`docs/overnight_experiments.md`](docs/overnight_experiments.md) |
| `v4` | Multi-shard Showdown (8 shards `c12`) + beliefs Bayesianos `/randbats` (`324`-dim) | `~500k` | `~1720` | `77.0%` | [`docs/overnight_experiments.md`](docs/overnight_experiments.md) |
| `v5` (Ensemble) | Ensemble `3× d128+d192` (`nn_trans_overnight_best.pt`, `351`-dim) | `3.86M` / `14.8 MB` | `1776.6` | `82.3%`–`83.0%` | [`docs/v5_ladder_results.md`](docs/v5_ladder_results.md) |
| **`v5` (Tiny Campeón)** | **`EntityTransformerNet` destilado KL + PFSP PPO (`nn_v5_tiny.pt`, `351`-dim)** | **`107k` / `442 KB`** | **`1779.4`** | **`84.7%`** | [`docs/v5_ladder_results.md`](docs/v5_ladder_results.md) |

---

## Estructura del Repositorio

```text
poke-showdown-harness/
├── benchmarks/
│   ├── protocol.md            # Reglas oficiales Gen1-Bench v1/v2, Fair Play y Elo
│   └── llm_suite.json         # Suite declarativa de LLMs y tasas RPM
├── docs/
│   ├── llm_leaderboard.md     # Ranking unificado Bradley-Terry + tablas v1 y v2
│   ├── overnight_experiments.md
│   └── v5_ladder_results.md
├── docker/
│   └── Dockerfile.showdown    # Servidor Pokémon Showdown local reproducible
├── scripts/
│   ├── benchmark.py           # CLI de evaluación individual y DuckDB
│   ├── elo_tournament.py      # Torneo round-robin Bradley-Terry + bootstrap CI
│   ├── play_live.py           # Cliente en vivo para play.pokemonshowdown.com
│   ├── run_llm_suite.py       # Runner nocturno reanudable y publicador de Elo
│   └── train_ppo.py           # Entrenamiento multi-shard PPO / PFSP + destilación KL
├── src/poke_harness/
│   ├── agents/                # llm_agent.py (gen1-bench-2.0), nn_agent.py, nn_model.py
│   ├── core/                  # state.py, actions.py, gen1_physics.py, gen1_randbats.py, storage.py
│   └── training/              # parallel_rollout.py, selfplay.py
└── tests/                     # Suite unitaria completa (unittest)
```

---

## Tests

```bash
uv run python -m unittest discover -s tests -v
```
