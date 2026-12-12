# Protocolo Oficial PokeBench (`v1` y `v2`)

**Versión del harness:** `gen1-bench-2.0`  
**Formato oficial:** `gen1randombattle` (Pokémon Showdown local en `127.0.0.1:8001`)  
**Concurrencia para LLMs:** `--max-concurrent 1` (secuencial por modelo, preservando *Prompt Caching* y respetando límites RPM)

---

## 1. Arquitectura en Dos Niveles (`50` Partidas Estándar)

Para evaluar modelos lingüísticos de forma justa, reproducible y con señal estadística suficiente frente a costes de API acotados, **PokeBench** fija un estándar uniforme de **`50` partidas** en ambos niveles:

### `PokeBench v1` — Standard Tier (`50` partidas vs `heuristic`)
- **Rival:** `SimpleHeuristicsPlayer` (`heuristic`, ancla fija **`1500.0 Elo`**).
- **Alcance:** Obligatorio para **todos** los LLMs de la suite.
- **Propósito:**
  1. Anclar de forma directa y comparable cada LLM sobre la escala Elo unificada Bradley-Terry (`heuristic = 1500.0`).
  2. Discriminar con alta resolución entre modelos gratuitos, generalistas y de razonamiento antes de enfrentarlos a agentes neuronales superhumanos.

### `PokeBench v2` — Hard Tier (`50` partidas vs `PokeBench-Ref`)
- **Rival:** **`PokeBench-Ref`** ([`models/nn_v5_tiny.pt`](../models/nn_v5_tiny.pt), `107k params · 442 KB`, **`~3.0 ms/turno`** en CPU local, agente calibrador de techo).
- **Criterio de acceso (`tier: "auto"` vs `tier: "both"`):**
  1. **Modelos frontera declarados explícitamente:** configurados con `"tier": "both"` (o `--tier v2` / `--tier both`).
  2. **Promoción automática desde `v1`:** cualquier modelo configurado con `"tier": "auto"` que alcance **`>= 50.0 %` de win rate (`>= 25/50` victorias) en `PokeBench v1`** promociona automáticamente a disputar **`50` partidas en `PokeBench v2`**.
  3. **Higiene y trazabilidad:** las evaluaciones históricas `gen1-bench-1.0` permanecen archivadas intactas en [`data/benchmark.duckdb`](../data/benchmark.duckdb), pero el leaderboard oficial de **PokeBench** (`docs/llm_leaderboard.md`) solo computa e incluye evaluaciones limpias bajo `gen1-bench-2.0` (consolidadas mediante `v1_db_agent_id` / `v2_db_agent_id` sin duplicar modelos).
  4. **Normalización de costes:** los tokens medidos en `benchmark.duckdb` y la telemetría de caché se valoran con tarifas públicas estándar declaradas en [`benchmarks/pricing.json`](pricing.json) (`$0.00` en inferencia local para `PokeBench-Ref`).

---

## 2. Garantías de Fair Play (Cero Fugas de Información)

Todo lo que recibe `LLMHarnessPlayer` procede exclusivamente de información pública del combate más estimadores deterministas legales de Generación 1:

1. **Cero acceso a estado oculto del rival:** el serializador opera únicamente sobre `BattleState` extraído del `AbstractBattle` visible del jugador; jamás inspecciona `opp_battle`, Pokémon no revelados ni movimientos reales ocultos del oponente.
2. **Paridad de herramientas con el agente neuronal y un jugador humano:**
   - **Listado oficial `/randbats`:** `revealed_moves`, `possible_unrevealed_moves` (pool oficial de `gen1_randbats_priors.json` descontando los ya vistos) y `slots_remaining` para el activo y la banca revelada rival.
   - **Probabilidades Bayesianas legales:** `prob_sleep`, `prob_para`, `prob_explosion`, `prob_recovery`, `prob_setup`, `prob_freeze_ice` y `expected_unrevealed_max_dmg` condicionadas en `possible_unrevealed_moves` y `slots_remaining`.
   - **Calculador determinista Gen 1 (`gen1_physics.py`):** para cada movimiento propio disponible, daño esperado (`expected_damage`, `expected_damage_pct`), multiplicador de tipo (`type_multiplier`), etiqueta `ko_label` (`"OHKO"` / `"2HKO"` / `null`), tasa de crítico Gen 1 (`crit_rate_pct` usando `BaseSpeed / 512` y `8x` en movimientos high-crit), además de velocidades efectivas (`my_effective_speed` vs `opp_effective_speed` con parálisis `0.25x` y boosts) y orden (`moves_first`).
   - **Historial corto y cláusulas (`BattleHistoryTracker`):** últimos `4` turnos (`recent_history`) junto con los flags `sleep_clause_active`, `freeze_clause_active`, `my_sleep_turns`, `opp_sleep_turns` y `opp_must_recharge`.
   - **Matchups de banca:** `speed_vs_opp_active`, `type_matchup`, `opp_expected_damage_vs_bench`, `bench_max_expected_damage_vs_opp` y `bench_is_safe_pivot` para cada Pokémon vivo en banca.
3. **Razonamiento previo a la acción (`reasoning -> action_id`):** el esquema Pydantic `TurnDecision` exige emitir `reasoning` (máx. `2–3` frases sobre velocidad, daño/KO, estado y cambio) **antes** que `action_id` para beneficiar tanto a modelos sin thinking como a modelos híbridos.
4. **Prefijo estático cacheable (`>= 2.048` tokens):** `CACHE_FRIENDLY_SYSTEM_PROMPT` (`~2,904` tokens `cl100k_base`) es 100 % idéntico byte a byte entre turnos y partidas, sin nombres de especies ni datos dinámicos, maximizando el *Prompt Caching*.

---

## 3. Versionado del Harness y Trazabilidad en DuckDB

| Versión | Cambios Clave respecto a la Anterior |
| --- | --- |
| `gen1-bench-1.0` | `CACHE_FRIENDLY_SYSTEM_PROMPT`, tooltips públicos `/randbats`, `AsyncRateLimiter` + backoff `429`/`503`. Base histórica de los primeros duelos `v2` (`nim-nemotron-3.5-super-120b`, `zai-glm-4.5-flash`). |
| `gen1-bench-2.0` | Esquema `reasoning -> action_id`, calculador de daño/KO/`crit_rate_pct`/velocidades efectivas, historial de 4 turnos + cláusulas explícitas, probabilidades Bayesianas `/randbats` y métricas de cambio seguro en banca (`bench_is_safe_pivot`). |

Todas las partidas se almacenan de forma **aditiva** en `data/benchmark.duckdb` (`battles` y `turns`) identificadas por `(agent_name, opponent_name)`. Nunca se eliminan filas históricas. El runner [`scripts/run_llm_suite.py`](../scripts/run_llm_suite.py) consulta `(agent_name, opponent_name)` al inicio y ejecuta únicamente las partidas que falten hasta completar `games_per_tier` (`50`).

---

## 4. Escala Elo Unificada (Bradley-Terry + Bootstrap)

Para situar en una misma clasificación los agentes aleatorios, heurísticos, redes neuronales RL (`v2`–`v5`) y los LLMs:
- Se parte de la matriz completa de 9 agentes (`150` partidas/par) en [`data/elo_tournament_v5_final.json`](../data/elo_tournament_v5_final.json).
- Se añaden los resultados registrados en `data/benchmark.duckdb` de cada LLM frente a `heuristic` (`Gen1-Bench v1`) y/o `nn:nn_v5_tiny.pt` (`Gen1-Bench v2`).
- Se ajusta el modelo Bradley-Terry (`fit_bradley_terry_elo`, `prior_win = 0.25`, ancla **`heuristic = 1500.0`**) junto con intervalos de confianza bootstrap al 95 % (`1,000` réplicas), guardando el resultado en `docs/llm_leaderboard.md` y `data/llm_suite_report.json`.

---

## 5. Cómo Añadir un Proveedor o Modelo Nuevo

1. Configura la clave de API correspondiente en `.env` (nunca la subas a git):
   - NVIDIA NIM (`nvidia:<model_id>`): `NVIDIA_API_KEY`
   - Z.ai (`zai:<model_id>`): `ZAI_API_KEY`
   - OpenRouter (`openrouter:<model_id>`): `OPENROUTER_API_KEY`
   - Proveedores nativos PydanticAI (`openai:<id>`, `anthropic:<id>`, `google:<id>`, etc.): su variable estándar (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).
2. Si agregas un nuevo prefijo personalizado, implementa su resolución en `_resolve_model_and_settings` y en `_sanitize_error` dentro de [`src/poke_harness/agents/llm_agent.py`](../src/poke_harness/agents/llm_agent.py).
3. Declara el modelo en [`benchmarks/llm_suite.json`](llm_suite.json) (`id`, `provider`, `model`, `rpm`, `max_tokens`, `thinking`, `prompted_output`, `tier`, `games_per_tier`, `enabled`) y valídalo primero con un pre-flight automático ejecutando:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/run_llm_suite.py --only <id-del-modelo>
```
