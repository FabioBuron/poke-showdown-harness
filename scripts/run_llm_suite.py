"""Declarative, resumable Gen1-Bench v1/v2 LLM suite runner and unified Elo publisher."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from dotenv import load_dotenv
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.battle import Move, Pokemon
from poke_env.player import Player, SimpleHeuristicsPlayer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from poke_harness.agents.llm_agent import (  # noqa: E402
    HARNESS_VERSION,
    LLMHarnessPlayer,
    _sanitize_error,
)
from poke_harness.agents.nn_agent import NNHarnessPlayer  # noqa: E402
from poke_harness.core.actions import (  # noqa: E402
    action_id_to_order,
    get_action_mask,
    get_legal_action_ids,
)
from poke_harness.core.state import extract_battle_state  # noqa: E402
from poke_harness.core.storage import MetricsStore  # noqa: E402

try:  # noqa: E402
    from scripts.elo_tournament import bootstrap_bradley_terry_elo, fit_bradley_terry_elo
except ImportError:  # pragma: no cover
    from elo_tournament import bootstrap_bradley_terry_elo, fit_bradley_terry_elo

logger = logging.getLogger(__name__)

DEFAULT_SUITE_PATH = _REPO_ROOT / "benchmarks" / "llm_suite.json"
DEFAULT_PRICING_PATH = _REPO_ROOT / "benchmarks" / "pricing.json"
DEFAULT_DB_PATH = _REPO_ROOT / "data" / "benchmark.duckdb"
DEFAULT_ELO_BASE_PATH = _REPO_ROOT / "data" / "elo_tournament_v5_final.json"
DEFAULT_REPORT_PATH = _REPO_ROOT / "data" / "llm_suite_report.json"
DEFAULT_LEADERBOARD_PATH = _REPO_ROOT / "docs" / "llm_leaderboard.md"

V1_OPPONENT_SPEC = "heuristic"
V1_OPPONENT_NAME = "heuristic"
V2_OPPONENT_SPEC = str(_REPO_ROOT / "models" / "nn_v5_tiny.pt")
V2_OPPONENT_NAME = "nn:nn_v5_tiny.pt"
REF_AGENT_DISPLAY_NAME = "PokeBench-Ref"
OFFICIAL_CALIBRATION_AGENTS = frozenset({V2_OPPONENT_NAME, V1_OPPONENT_NAME, "random"})

_NON_LLM_EXACT_NAMES = frozenset({"random", "heuristic"})
_NON_LLM_PREFIXES = ("nn:", "nn_")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_pricing_config(pricing_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load public standard API pricing rates keyed by model id."""
    if pricing_path is None:
        return {}
    path = Path(pricing_path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        return {}
    return {str(k): dict(v) for k, v in models.items() if isinstance(v, dict)}


def compute_api_cost_per_100_games(
    *,
    total_battles: int,
    total_input_tokens: int,
    total_output_tokens: int,
    cache_hit_ratio: float | None,
    pricing_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Estimate commercial API USD cost (total and normalized per 100 games)."""
    ratio = max(0.0, min(1.0, float(cache_hit_ratio))) if cache_hit_ratio is not None else 0.0
    est_cached = int(round(max(0, total_input_tokens) * ratio))
    est_uncached = max(0, max(0, total_input_tokens) - est_cached)
    if pricing_entry is None:
        return {
            "estimated_cached_input_tokens": est_cached,
            "estimated_uncached_input_tokens": est_uncached,
            "total_cost_usd": None,
            "cost_per_100_games_usd": None,
        }

    in_rate = float(pricing_entry.get("input_per_1m_usd", 0.0) or 0.0)
    ca_rate = float(pricing_entry.get("cached_input_per_1m_usd", in_rate) or 0.0)
    out_rate = float(pricing_entry.get("output_per_1m_usd", 0.0) or 0.0)
    total_cost = (
        (est_uncached / 1_000_000.0) * in_rate
        + (est_cached / 1_000_000.0) * ca_rate
        + (max(0, total_output_tokens) / 1_000_000.0) * out_rate
    )
    per_100 = (total_cost * (100.0 / total_battles)) if total_battles > 0 else None
    return {
        "estimated_cached_input_tokens": est_cached,
        "estimated_uncached_input_tokens": est_uncached,
        "total_cost_usd": round(float(total_cost), 6),
        "cost_per_100_games_usd": round(float(per_100), 4) if per_100 is not None else None,
    }


def _tier_db_agent_id(entry: dict[str, Any] | None, tier: str, fallback_id: str = "") -> str:
    """Resolve the DuckDB ``agent_name`` holding official clean records for a tier."""
    if not entry:
        return fallback_id
    key = "v1_db_agent_id" if tier == "v1" else "v2_db_agent_id"
    mapped = entry.get(key)
    return str(mapped).strip() if mapped else str(entry["id"])


def _alias_db_agent_ids(suite_entries: list[dict[str, Any]]) -> set[str]:
    """Collect remapped historical/variant DB agent ids merged into canonical suite entries."""
    aliases: set[str] = set()
    for entry in suite_entries:
        canonical = str(entry["id"])
        for key in ("v1_db_agent_id", "v2_db_agent_id"):
            mapped = entry.get(key)
            if mapped and str(mapped).strip() != canonical:
                aliases.add(str(mapped).strip())
    return aliases


def _is_excluded_db_agent(name: str, alias_ids: set[str]) -> bool:
    """Exclude legacy `-h2` staging duplicates so each canonical model appears once."""
    return name in alias_ids or name.endswith("-h2")


def _resolve_tier_telemetry(
    runtime_telemetry: dict[str, dict[str, dict[str, Any]]] | None,
    agent_id: str,
    db_agent_id: str,
    tier: str,
) -> dict[str, Any]:
    """Return runtime cache/429 telemetry for a canonical entry or its mapped DB id."""
    if not runtime_telemetry:
        return {}
    direct = (runtime_telemetry.get(agent_id) or {}).get(tier)
    if isinstance(direct, dict) and direct:
        return direct
    if db_agent_id and db_agent_id != agent_id:
        aliased = (runtime_telemetry.get(db_agent_id) or {}).get(tier)
        if isinstance(aliased, dict):
            return aliased
    return {}


def _combined_cache_ratio(
    tele_v1: dict[str, Any],
    tele_v2: dict[str, Any],
) -> float | None:
    """Compute weighted cache hit ratio across available v1 and v2 session telemetry."""
    sess_in = 0
    sess_ca = 0
    for t in (tele_v1, tele_v2):
        if isinstance(t, dict) and (t.get("input_tokens") or 0) > 0:
            sess_in += int(t.get("input_tokens", 0) or 0)
            sess_ca += int(t.get("cached_tokens", 0) or 0)
    return float(sess_ca / sess_in) if sess_in > 0 else None


def load_suite_config(
    suite_path: str | Path,
    *,
    only_ids: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and validate ``llm_suite.json``, returning (meta, all_entries, selected_entries)."""
    path = Path(suite_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        meta: dict[str, Any] = {
            "schema_version": HARNESS_VERSION,
            "battle_format": "gen1randombattle",
            "default_games_per_tier": 50,
            "promote_threshold": 0.50,
        }
        entries = list(raw)
    elif isinstance(raw, dict) and isinstance(raw.get("models"), list):
        meta = {k: v for k, v in raw.items() if k != "models"}
        entries = list(raw["models"])
    else:
        raise ValueError(f"Invalid suite file format at {path}: expected object with 'models' list.")

    normalized_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in entries:
        model_id = str(item["id"]).strip()
        if not model_id or model_id in seen_ids:
            raise ValueError(f"Duplicate or empty suite entry id: {model_id!r}")
        seen_ids.add(model_id)
        tier = str(item.get("tier", "auto")).strip().lower()
        if tier not in {"v1", "v2", "both", "auto"}:
            raise ValueError(f"Invalid tier {tier!r} for model {model_id!r}")
        v1_db = str(item["v1_db_agent_id"]).strip() if item.get("v1_db_agent_id") else None
        v2_db = str(item["v2_db_agent_id"]).strip() if item.get("v2_db_agent_id") else None
        normalized_entries.append(
            {
                "id": model_id,
                "provider": str(item.get("provider", "custom")).strip(),
                "model": str(item["model"]).strip(),
                "v1_db_agent_id": v1_db,
                "v2_db_agent_id": v2_db,
                "rpm": float(item["rpm"]) if item.get("rpm") is not None else None,
                "max_tokens": (
                    int(item["max_tokens"]) if item.get("max_tokens") is not None else None
                ),
                "thinking": item.get("thinking", "disabled"),
                "prompted_output": bool(item.get("prompted_output", False)),
                "tier": tier,
                "games_per_tier": int(
                    item.get("games_per_tier", meta.get("default_games_per_tier", 50))
                ),
                "enabled": bool(item.get("enabled", True)),
                "notes": str(item.get("notes", "")),
            }
        )

    if only_ids:
        unknown = sorted(only_ids - seen_ids)
        if unknown:
            raise ValueError(f"Unknown model id(s) in --only: {', '.join(unknown)}")
        selected = [e for e in normalized_entries if e["id"] in only_ids]
    else:
        selected = [e for e in normalized_entries if e["enabled"]]

    return meta, normalized_entries, selected


def query_tier_stats(
    store: MetricsStore,
    agent_name: str,
    opponent_name: str,
) -> dict[str, Any]:
    """Query completed battle and turn telemetry for ``(agent_name, opponent_name)``."""
    conn = store._require_conn()
    b_row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_battles,
            COALESCE(SUM(CASE WHEN won THEN 1 ELSE 0 END), 0) AS wins,
            COALESCE(AVG(my_remaining_pokemon - opponent_remaining_pokemon), 0.0) AS avg_margin
        FROM battles
        WHERE agent_name = ? AND opponent_name = ?
        """,
        [agent_name, opponent_name],
    ).fetchone()

    t_row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_turns,
            COALESCE(AVG(t.latency_ms), 0.0) AS avg_latency_ms,
            COALESCE(SUM(CASE WHEN t.used_fallback THEN 1 ELSE 0 END), 0) AS total_fallbacks,
            COALESCE(SUM(t.input_tokens), 0) AS total_input_tokens,
            COALESCE(SUM(t.output_tokens), 0) AS total_output_tokens
        FROM turns t
        INNER JOIN battles b
            ON t.battle_id = b.battle_id
            AND t.agent_name = b.agent_name
        WHERE b.agent_name = ? AND b.opponent_name = ?
        """,
        [agent_name, opponent_name],
    ).fetchone()

    total_battles = int(b_row[0]) if b_row else 0
    wins = int(b_row[1]) if b_row else 0
    win_rate = float(wins / total_battles) if total_battles > 0 else 0.0
    avg_margin = float(b_row[2]) if b_row and total_battles > 0 else 0.0

    total_turns = int(t_row[0]) if t_row else 0
    avg_latency_ms = float(t_row[1]) if t_row and total_turns > 0 else 0.0
    total_fallbacks = int(t_row[2]) if t_row and total_turns > 0 else 0
    fallback_rate = float(total_fallbacks / total_turns) if total_turns > 0 else 0.0
    total_input_tokens = int(t_row[3]) if t_row else 0
    total_output_tokens = int(t_row[4]) if t_row else 0

    return {
        "agent_name": agent_name,
        "opponent_name": opponent_name,
        "total_battles": total_battles,
        "wins": wins,
        "win_rate": win_rate,
        "avg_margin": avg_margin,
        "total_turns": total_turns,
        "avg_latency_ms": avg_latency_ms,
        "total_fallbacks": total_fallbacks,
        "fallback_rate": fallback_rate,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
    }


def query_ref_latency_ms(store: MetricsStore) -> float:
    """Query average CPU inference latency (ms/turn) for PokeBench-Ref (nn_v5_tiny)."""
    conn = store._require_conn()
    row = conn.execute(
        """
        SELECT AVG(latency_ms)
        FROM turns
        WHERE agent_name IN ('nn_v5_tiny', 'nn:nn_v5_tiny.pt')
        """
    ).fetchone()
    if row and row[0] is not None:
        return float(row[0])
    return 3.0


def list_llm_agents_in_db(
    store: MetricsStore,
    suite_ids: set[str],
    *,
    excluded_ids: set[str] | None = None,
) -> list[str]:
    """Return sorted distinct canonical LLM agent names with PokeBench v1 or v2 records."""
    conn = store._require_conn()
    aliases = excluded_ids or set()
    rows = conn.execute(
        """
        SELECT DISTINCT agent_name
        FROM battles
        WHERE opponent_name IN (?, ?)
        ORDER BY agent_name ASC
        """,
        [V1_OPPONENT_NAME, V2_OPPONENT_NAME],
    ).fetchall()
    agents: list[str] = []
    for (name,) in rows:
        name_str = str(name)
        if _is_excluded_db_agent(name_str, aliases):
            continue
        if name_str in suite_ids or (
            name_str not in _NON_LLM_EXACT_NAMES
            and not name_str.startswith(_NON_LLM_PREFIXES)
        ):
            agents.append(name_str)
    return agents


def _build_preflight_battle(agent_id: str) -> Any:
    """Create a minimal public Gen 1 battle snapshot for 1-call JSON pre-flight."""
    pikachu = Pokemon(gen=1, species="pikachu")
    pikachu._moves["thunderbolt"] = Move("thunderbolt", gen=1)
    pikachu._moves["thunderwave"] = Move("thunderwave", gen=1)
    pikachu.set_hp("80/100")
    pikachu._active = True
    pikachu._level = 80

    snorlax = Pokemon(gen=1, species="snorlax")
    snorlax._moves["bodyslam"] = Move("bodyslam", gen=1)
    snorlax.set_hp("100/100")
    snorlax._level = 80

    gyarados = Pokemon(gen=1, species="gyarados")
    gyarados.set_hp("50/100")
    gyarados._active = True
    gyarados._level = 74

    return SimpleNamespace(
        battle_tag=f"preflight-{agent_id}",
        turn=1,
        active_pokemon=pikachu,
        opponent_active_pokemon=gyarados,
        available_moves=[pikachu._moves["thunderbolt"], pikachu._moves["thunderwave"]],
        available_switches=[snorlax],
        team={"p1: Pikachu": pikachu, "p1: Snorlax": snorlax},
        opponent_team={"p2: Gyarados": gyarados},
        force_switch=False,
        won=None,
        finished=False,
        opponent_username="preflight-opponent",
        max_team_size=6,
    )


def run_preflight(entry: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Run 1 real LLM call (without DuckDB persistence) to verify JSON schema & availability."""
    battle = _build_preflight_battle(entry["id"])
    state = extract_battle_state(battle)
    legal_ids = get_legal_action_ids(battle)
    mask = get_action_mask(battle)

    dummy_store: Any = None
    player: LLMHarnessPlayer | None = None
    try:
        player = LLMHarnessPlayer(
            agent_name=entry["id"],
            metrics_store=dummy_store,
            model_name=entry["model"],
            retries=1,
            retry_wait_seconds=1.5,
            api_retry_attempts=1,
            max_rpm=entry.get("rpm"),
            max_rate_limit_retries=2,
            prompted_output=bool(entry.get("prompted_output", False)),
            max_tokens=entry.get("max_tokens"),
            thinking=entry.get("thinking"),
            start_listening=False,
        )
        decision = player.select_action(state, legal_ids, mask)
        if decision.used_fallback or decision.action_id not in legal_ids:
            return False, {
                "ok": False,
                "error": f"Pre-flight returned fallback or illegal action: {decision.action_id!r}",
            }
        # Ensure selected action maps to a legal BattleOrder cleanly.
        action_id_to_order(battle, decision.action_id)
        return True, {
            "ok": True,
            "action_id": decision.action_id,
            "input_tokens": decision.input_tokens,
            "output_tokens": decision.output_tokens,
            "cached_tokens": decision.cached_tokens,
        }
    except Exception as exc:
        return False, {
            "ok": False,
            "error": f"{type(exc).__name__}: {_sanitize_error(exc)}",
        }
    finally:
        if player is not None:
            player.close()


def _build_opponent_player(
    opponent_spec: str,
    *,
    battle_format: str,
    server_configuration: ServerConfiguration,
    account_configuration: AccountConfiguration,
) -> Player:
    if opponent_spec == V1_OPPONENT_SPEC:
        return SimpleHeuristicsPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            account_configuration=account_configuration,
            max_concurrent_battles=1,
        )
    return NNHarnessPlayer(
        agent_name=V2_OPPONENT_NAME,
        metrics_store=None,
        checkpoint_path=opponent_spec,
        deterministic=True,
        battle_format=battle_format,
        server_configuration=server_configuration,
        account_configuration=account_configuration,
        max_concurrent_battles=1,
    )


async def _cleanup_players(agent: LLMHarnessPlayer, opponent: Player) -> None:
    try:
        agent.close()
    finally:
        for player in (agent, opponent):
            ps_client = getattr(player, "ps_client", None)
            stop_fn = getattr(ps_client, "stop_listening", None)
            if callable(stop_fn):
                try:
                    await stop_fn()
                except Exception:
                    pass


def _accumulate_agent_usage(totals: dict[str, int], agent: LLMHarnessPlayer) -> None:
    """Add an LLMHarnessPlayer's cumulative usage counters into a tier-session dict."""
    usage = agent.get_usage_stats()
    totals["input_tokens"] += int(usage["total_input_tokens"])
    totals["output_tokens"] += int(usage["total_output_tokens"])
    totals["cached_tokens"] += int(usage["total_cached_tokens"])
    totals["llm_turns"] += int(usage["total_llm_turns"])
    totals["cache_hit_turns"] += int(usage["cache_hit_turns"])
    totals["rate_limit_429_count"] += int(usage["rate_limit_429_count"])
    totals["rate_limit_fatal_count"] += int(usage["rate_limit_fatal_count"])


def _build_battle_pair(
    *,
    entry: dict[str, Any],
    opponent_spec: str,
    opponent_name: str,
    store: MetricsStore,
    battle_format: str,
    server_config: ServerConfiguration,
    agent_name_override: str | None = None,
) -> tuple[LLMHarnessPlayer, Player]:
    """Instantiate a fresh (agent, opponent) Showdown player pair."""
    tag = uuid.uuid4().hex[:8]
    agent = LLMHarnessPlayer(
        agent_name=agent_name_override or entry["id"],
        metrics_store=store,
        model_name=entry["model"],
        opponent_name=opponent_name,
        battle_format=battle_format,
        server_configuration=server_config,
        account_configuration=AccountConfiguration(f"Ag{tag}", None),
        max_concurrent_battles=1,
        retries=1,
        retry_wait_seconds=1.5,
        api_retry_attempts=4,
        max_rpm=entry.get("rpm"),
        max_rate_limit_retries=6,
        prompted_output=bool(entry.get("prompted_output", False)),
        max_tokens=entry.get("max_tokens"),
        thinking=entry.get("thinking"),
    )
    opponent = _build_opponent_player(
        opponent_spec,
        battle_format=battle_format,
        server_configuration=server_config,
        account_configuration=AccountConfiguration(f"Op{tag}", None),
    )
    return agent, opponent


async def run_tier_battles(
    *,
    entry: dict[str, Any],
    tier: str,
    missing_games: int,
    target_games: int,
    store: MetricsStore,
    port: str,
    battle_format: str = "gen1randombattle",
    battle_timeout: float = 1200.0,
    max_consecutive_failures: int = 3,
) -> dict[str, Any]:
    """Play up to ``target_games`` battles for ``entry`` in ``tier`` with fault isolation."""
    opponent_spec = V1_OPPONENT_SPEC if tier == "v1" else V2_OPPONENT_SPEC
    opponent_name = V1_OPPONENT_NAME if tier == "v1" else V2_OPPONENT_NAME

    if missing_games <= 0:
        return {
            "status": "already_complete",
            "games_played_now": 0,
            "session_input_tokens": 0,
            "session_output_tokens": 0,
            "session_cached_tokens": 0,
            "session_llm_turns": 0,
            "session_cache_hit_turns": 0,
            "rate_limit_429_count": 0,
            "rate_limit_fatal_count": 0,
            "error": None,
        }

    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
    db_agent_id = _tier_db_agent_id(entry, tier, fallback_id=entry["id"])
    initial_battles = query_tier_stats(store, db_agent_id, opponent_name)["total_battles"]
    agent: LLMHarnessPlayer | None
    opponent: Player | None
    agent, opponent = _build_battle_pair(
        entry=entry,
        opponent_spec=opponent_spec,
        opponent_name=opponent_name,
        store=store,
        battle_format=battle_format,
        server_config=server_config,
        agent_name_override=db_agent_id,
    )

    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "llm_turns": 0,
        "cache_hit_turns": 0,
        "rate_limit_429_count": 0,
        "rate_limit_fatal_count": 0,
    }
    consecutive_failures = 0
    abort_reason: str | None = None
    attempts = 0
    max_attempts = missing_games + max_consecutive_failures * 3

    try:
        while attempts < max_attempts:
            current_stats = query_tier_stats(store, db_agent_id, opponent_name)
            if current_stats["total_battles"] >= target_games:
                break
            attempts += 1
            assert agent is not None and opponent is not None

            prev_battles = current_stats["total_battles"]
            prev_turns = agent.total_turns_played
            prev_fallbacks = agent.total_fallbacks_count
            prev_fatal_429 = agent.rate_limit_fatal_count

            try:
                await asyncio.wait_for(
                    agent.battle_against(opponent, n_battles=1),
                    timeout=battle_timeout,
                )
            except TimeoutError:
                consecutive_failures += 1
                abort_reason = (
                    f"Battle timeout after {battle_timeout:.0f}s "
                    f"(attempt {attempts}, completed={prev_battles}/{target_games})"
                )
                logger.warning("[%s/%s] %s", entry["id"], tier, abort_reason)
                _accumulate_agent_usage(totals, agent)
                await _cleanup_players(agent, opponent)
                agent = None
                opponent = None
                if consecutive_failures >= max_consecutive_failures:
                    break
                agent, opponent = _build_battle_pair(
                    entry=entry,
                    opponent_spec=opponent_spec,
                    opponent_name=opponent_name,
                    store=store,
                    battle_format=battle_format,
                    server_config=server_config,
                    agent_name_override=db_agent_id,
                )
                continue
            except Exception as exc:
                consecutive_failures += 1
                abort_reason = f"{type(exc).__name__}: {_sanitize_error(exc)}"
                logger.warning("[%s/%s] Battle failed: %s", entry["id"], tier, abort_reason)
                if consecutive_failures >= max_consecutive_failures:
                    break
                continue

            after_stats = query_tier_stats(store, db_agent_id, opponent_name)
            delta_battles = after_stats["total_battles"] - prev_battles
            delta_turns = agent.total_turns_played - prev_turns
            delta_fallbacks = agent.total_fallbacks_count - prev_fallbacks
            delta_fatal_429 = agent.rate_limit_fatal_count - prev_fatal_429

            fallback_storm = delta_turns >= 5 and (delta_fallbacks / delta_turns) >= 0.80
            if delta_battles <= 0 or delta_fatal_429 > 0 or fallback_storm:
                consecutive_failures += 1
                abort_reason = (
                    f"Unhealthy battle: delta_battles={delta_battles}, "
                    f"fatal_429={delta_fatal_429}, fallbacks={delta_fallbacks}/{delta_turns}"
                )
                logger.warning("[%s/%s] %s", entry["id"], tier, abort_reason)
                if consecutive_failures >= max_consecutive_failures:
                    break
            else:
                consecutive_failures = 0
                abort_reason = None
                done = after_stats["total_battles"]
                if done >= target_games or done % 5 == 0:
                    total_429 = totals["rate_limit_429_count"] + agent.rate_limit_429_count
                    print(
                        f"[{entry['id']}/{tier}] {done}/{target_games} | "
                        f"WR={after_stats['win_rate'] * 100:.1f}% | "
                        f"margin={after_stats['avg_margin']:+.2f} | "
                        f"lat={after_stats['avg_latency_ms']:.0f}ms | "
                        f"fb={after_stats['total_fallbacks']} | 429={total_429}",
                        flush=True,
                    )
    finally:
        if agent is not None and opponent is not None:
            _accumulate_agent_usage(totals, agent)
            await _cleanup_players(agent, opponent)

    final_stats = query_tier_stats(store, db_agent_id, opponent_name)
    games_played_now = max(0, final_stats["total_battles"] - initial_battles)
    if final_stats["total_battles"] >= target_games:
        status = "complete"
    elif consecutive_failures >= max_consecutive_failures:
        status = "aborted"
    else:
        status = "partial"

    return {
        "status": status,
        "games_played_now": games_played_now,
        "session_input_tokens": totals["input_tokens"],
        "session_output_tokens": totals["output_tokens"],
        "session_cached_tokens": totals["cached_tokens"],
        "session_llm_turns": totals["llm_turns"],
        "session_cache_hit_turns": totals["cache_hit_turns"],
        "rate_limit_429_count": totals["rate_limit_429_count"],
        "rate_limit_fatal_count": totals["rate_limit_fatal_count"],
        "error": abort_reason if status == "aborted" else None,
    }


def should_run_v1(cli_tier: str, entry_tier: str) -> bool:
    """Return True if Gen1-Bench v1 should be considered under CLI and entry tier settings."""
    if cli_tier == "v1":
        return True
    if cli_tier == "v2":
        return False
    if cli_tier == "both":
        return True
    # cli_tier == "auto"
    return entry_tier in {"v1", "both", "auto"}


def should_run_v2(
    *,
    cli_tier: str,
    entry_tier: str,
    v1_stats: dict[str, Any],
    v2_stats: dict[str, Any],
    target_games: int,
    promote_threshold: float,
) -> tuple[bool, str]:
    """Decide whether to run Gen1-Bench v2 and return ``(run_v2, reason)``."""
    if v2_stats["total_battles"] >= target_games:
        return False, "already_complete"

    if cli_tier == "v1":
        return False, "v1_only"
    if cli_tier == "v2":
        return True, "forced_v2"
    if cli_tier == "both":
        return True, "forced_both"

    # cli_tier == "auto"
    if entry_tier == "v1":
        return False, "entry_v1_only"
    if entry_tier in {"v2", "both"}:
        return True, f"frontier_{entry_tier}"

    if v1_stats["total_battles"] < target_games:
        return False, "v1_incomplete"
    if v1_stats["win_rate"] >= promote_threshold:
        return True, f"promoted_v1_wr_{v1_stats['win_rate'] * 100:.1f}pct"
    return False, f"not_promoted_v1_wr_{v1_stats['win_rate'] * 100:.1f}pct"


def _load_previous_telemetry(report_path: str | Path | None) -> dict[str, dict[str, dict[str, Any]]]:
    """Load persisted cache/429 runtime telemetry by ``[model_id][tier]`` if report exists."""
    if report_path is None:
        return {}
    path = Path(report_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cached = data.get("runtime_telemetry")
        return cached if isinstance(cached, dict) else {}
    except Exception:
        return {}


def _merge_runtime_telemetry(
    prev: dict[str, Any] | None,
    session_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Accumulate non-DuckDB runtime telemetry (cached tokens, 429 counters) across resumes."""
    base = dict(prev or {})
    out = {
        "cached_tokens": int(base.get("cached_tokens", 0) or 0),
        "input_tokens": int(base.get("input_tokens", 0) or 0),
        "output_tokens": int(base.get("output_tokens", 0) or 0),
        "llm_turns": int(base.get("llm_turns", 0) or 0),
        "cache_hit_turns": int(base.get("cache_hit_turns", 0) or 0),
        "rate_limit_429_count": int(base.get("rate_limit_429_count", 0) or 0),
        "rate_limit_fatal_count": int(base.get("rate_limit_fatal_count", 0) or 0),
    }
    if session_result is not None and int(session_result.get("games_played_now", 0)) > 0:
        out["cached_tokens"] += int(session_result.get("session_cached_tokens", 0) or 0)
        out["input_tokens"] += int(session_result.get("session_input_tokens", 0) or 0)
        out["output_tokens"] += int(session_result.get("session_output_tokens", 0) or 0)
        out["llm_turns"] += int(session_result.get("session_llm_turns", 0) or 0)
        out["cache_hit_turns"] += int(session_result.get("session_cache_hit_turns", 0) or 0)
        out["rate_limit_429_count"] += int(session_result.get("rate_limit_429_count", 0) or 0)
        out["rate_limit_fatal_count"] += int(session_result.get("rate_limit_fatal_count", 0) or 0)

    denom = out["input_tokens"]
    out["cache_hit_ratio"] = float(out["cached_tokens"] / denom) if denom > 0 else None
    return out


def compute_unified_elo(
    *,
    store: MetricsStore,
    elo_base_path: str | Path,
    suite_entries: list[dict[str, Any]],
    runtime_telemetry: dict[str, dict[str, dict[str, Any]]] | None = None,
    pricing_models: dict[str, dict[str, Any]] | None = None,
    n_bootstrap: int = 1000,
) -> list[dict[str, Any]]:
    """Compute unified Bradley-Terry Elo across official calibration baselines and clean LLMs."""
    base_data = json.loads(Path(elo_base_path).read_text(encoding="utf-8"))
    pairwise = base_data["pairwise"]
    base_agents: list[str] = list(pairwise["agents"])
    base_wins = np.asarray(pairwise["wins"], dtype=np.float64)
    base_games = np.asarray(pairwise["games"], dtype=np.float64)

    base_rankings_by_name = {
        str(r["agent"]): r for r in base_data.get("rankings", ())
    }
    anchor_idx = base_agents.index(V1_OPPONENT_NAME)
    tiny_idx = base_agents.index(V2_OPPONENT_NAME)

    suite_by_id = {e["id"]: e for e in suite_entries}
    alias_ids = _alias_db_agent_ids(suite_entries)
    llm_candidates = [
        name
        for name in sorted(
            set(suite_by_id)
            | set(list_llm_agents_in_db(store, set(suite_by_id), excluded_ids=alias_ids))
        )
        if not _is_excluded_db_agent(name, alias_ids)
    ]

    llm_records: dict[str, dict[str, Any]] = {}
    active_llms: list[str] = []
    for agent_id in llm_candidates:
        entry = suite_by_id.get(agent_id)
        v1_db_id = _tier_db_agent_id(entry, "v1", fallback_id=agent_id)
        v2_db_id = _tier_db_agent_id(entry, "v2", fallback_id=agent_id)
        v1 = query_tier_stats(store, v1_db_id, V1_OPPONENT_NAME)
        v2 = query_tier_stats(store, v2_db_id, V2_OPPONENT_NAME)
        total_g = v1["total_battles"] + v2["total_battles"]
        if total_g > 0:
            llm_records[agent_id] = {
                "v1": v1,
                "v2": v2,
                "v1_db_id": v1_db_id,
                "v2_db_id": v2_db_id,
                "total_games": total_g,
            }
            active_llms.append(agent_id)

    all_agents = base_agents + active_llms
    n_total = len(all_agents)
    wins_mat = np.zeros((n_total, n_total), dtype=np.float64)
    games_mat = np.zeros((n_total, n_total), dtype=np.float64)
    n_base = len(base_agents)
    wins_mat[:n_base, :n_base] = base_wins
    games_mat[:n_base, :n_base] = base_games

    for offset, agent_id in enumerate(active_llms):
        idx = n_base + offset
        rec = llm_records[agent_id]
        v1 = rec["v1"]
        v2 = rec["v2"]
        if v1["total_battles"] > 0:
            w1 = float(v1["wins"])
            g1 = float(v1["total_battles"])
            wins_mat[idx, anchor_idx] = w1
            wins_mat[anchor_idx, idx] = g1 - w1
            games_mat[idx, anchor_idx] = g1
            games_mat[anchor_idx, idx] = g1
        if v2["total_battles"] > 0:
            w2 = float(v2["wins"])
            g2 = float(v2["total_battles"])
            wins_mat[idx, tiny_idx] = w2
            wins_mat[tiny_idx, idx] = g2 - w2
            games_mat[idx, tiny_idx] = g2
            games_mat[tiny_idx, idx] = g2

    elo = fit_bradley_terry_elo(
        wins_mat,
        games_mat,
        anchor_idx=anchor_idx,
        anchor_elo=1500.0,
        prior_win=0.25,
    )
    ci_low, ci_high = bootstrap_bradley_terry_elo(
        wins_mat,
        games_mat,
        anchor_idx=anchor_idx,
        anchor_elo=1500.0,
        n_bootstrap=n_bootstrap,
        seed=42,
        prior_win=0.25,
    )

    ref_latency_ms = query_ref_latency_ms(store)
    pricing_map = pricing_models or {}
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(all_agents):
        if idx < n_base:
            if name not in OFFICIAL_CALIBRATION_AGENTS:
                continue
            base_r = base_rankings_by_name.get(name, {})
            if name == V2_OPPONENT_NAME:
                display_name = REF_AGENT_DISPLAY_NAME
                kind = "Calibration Agent (107k · 442 KB)"
                pricing_entry = pricing_map.get(REF_AGENT_DISPLAY_NAME) or pricing_map.get(name)
                cost_info = compute_api_cost_per_100_games(
                    total_battles=100,
                    total_input_tokens=0,
                    total_output_tokens=0,
                    cache_hit_ratio=None,
                    pricing_entry=pricing_entry or {"input_per_1m_usd": 0.0, "cached_input_per_1m_usd": 0.0, "output_per_1m_usd": 0.0},
                )
                rows.append(
                    {
                        "agent": display_name,
                        "db_agent": name,
                        "model_ref": "models/nn_v5_tiny.pt",
                        "kind": kind,
                        "provider": "local-cpu",
                        "thinking": "—",
                        "elo": round(float(elo[idx]), 2),
                        "ci_low": round(float(ci_low[idx]), 2),
                        "ci_high": round(float(ci_high[idx]), 2),
                        "v1_stats": None,
                        "v2_stats": None,
                        "total_games": int(base_r.get("total_games", games_mat[idx].sum())),
                        "avg_margin": float(base_r.get("avg_margin", 0.0)),
                        "total_turns": 0,
                        "avg_latency_ms": round(ref_latency_ms, 2),
                        "total_fallbacks": 0,
                        "fallback_rate": 0.0,
                        "total_input_tokens": 0,
                        "total_output_tokens": 0,
                        "estimated_cached_tokens": 0,
                        "cache_hit_ratio": None,
                        "cost_per_100_games_usd": cost_info["cost_per_100_games_usd"],
                    }
                )
            else:
                kind = "Heuristic (Anchor)" if name == "heuristic" else "Random Baseline"
                rows.append(
                    {
                        "agent": name,
                        "kind": kind,
                        "provider": "baseline",
                        "thinking": "—",
                        "elo": round(float(elo[idx]), 2),
                        "ci_low": round(float(ci_low[idx]), 2),
                        "ci_high": round(float(ci_high[idx]), 2),
                        "v1_stats": None,
                        "v2_stats": None,
                        "total_games": int(base_r.get("total_games", games_mat[idx].sum())),
                        "avg_margin": float(base_r.get("avg_margin", 0.0)),
                        "total_turns": 0,
                        "avg_latency_ms": None,
                        "total_fallbacks": 0,
                        "fallback_rate": 0.0,
                        "total_input_tokens": 0,
                        "total_output_tokens": 0,
                        "estimated_cached_tokens": 0,
                        "cache_hit_ratio": None,
                        "cost_per_100_games_usd": None,
                    }
                )
        else:
            rec = llm_records[name]
            v1 = rec["v1"]
            v2 = rec["v2"]
            tot_g = rec["total_games"]
            entry = suite_by_id.get(name, {})
            weighted_margin = (
                v1["avg_margin"] * v1["total_battles"] + v2["avg_margin"] * v2["total_battles"]
            ) / tot_g
            tot_turns = int(v1["total_turns"] + v2["total_turns"])
            avg_lat = (
                (v1["avg_latency_ms"] * v1["total_turns"] + v2["avg_latency_ms"] * v2["total_turns"])
                / tot_turns
                if tot_turns > 0
                else 0.0
            )
            tot_fb = int(v1["total_fallbacks"] + v2["total_fallbacks"])
            fb_rate = float(tot_fb / tot_turns) if tot_turns > 0 else 0.0
            tot_in = int(v1["total_input_tokens"] + v2["total_input_tokens"])
            tot_out = int(v1["total_output_tokens"] + v2["total_output_tokens"])
            tele_v1 = (
                _resolve_tier_telemetry(runtime_telemetry, name, rec["v1_db_id"], "v1")
                if v1["total_battles"] > 0
                else {}
            )
            tele_v2 = (
                _resolve_tier_telemetry(runtime_telemetry, name, rec["v2_db_id"], "v2")
                if v2["total_battles"] > 0
                else {}
            )
            cache_ratio = _combined_cache_ratio(tele_v1, tele_v2)
            cost_info = compute_api_cost_per_100_games(
                total_battles=tot_g,
                total_input_tokens=tot_in,
                total_output_tokens=tot_out,
                cache_hit_ratio=cache_ratio,
                pricing_entry=pricing_map.get(name),
            )
            rows.append(
                {
                    "agent": name,
                    "kind": f"LLM ({entry['provider']})" if entry else "LLM",
                    "provider": str(entry.get("provider", "custom")),
                    "thinking": str(entry.get("thinking", "n/a")),
                    "elo": round(float(elo[idx]), 2),
                    "ci_low": round(float(ci_low[idx]), 2),
                    "ci_high": round(float(ci_high[idx]), 2),
                    "v1_stats": v1,
                    "v2_stats": v2,
                    "total_games": int(tot_g),
                    "avg_margin": round(float(weighted_margin), 2),
                    "total_turns": tot_turns,
                    "avg_latency_ms": round(float(avg_lat), 2),
                    "total_fallbacks": tot_fb,
                    "fallback_rate": fb_rate,
                    "total_input_tokens": tot_in,
                    "total_output_tokens": tot_out,
                    "estimated_cached_tokens": cost_info["estimated_cached_input_tokens"],
                    "cache_hit_ratio": cache_ratio,
                    "cost_per_100_games_usd": cost_info["cost_per_100_games_usd"],
                }
            )

    rows.sort(key=lambda r: r["elo"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def build_tier_table_rows(
    *,
    store: MetricsStore,
    suite_entries: list[dict[str, Any]],
    runtime_telemetry: dict[str, dict[str, dict[str, Any]]],
    tier: str,
    model_outcomes: dict[str, dict[str, Any]],
    promote_threshold: float,
    pricing_models: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Assemble sorted per-tier metrics rows combining clean DuckDB records and telemetry."""
    opponent_name = V1_OPPONENT_NAME if tier == "v1" else V2_OPPONENT_NAME
    suite_by_id = {e["id"]: e for e in suite_entries}
    alias_ids = _alias_db_agent_ids(suite_entries)
    agent_ids = [
        aid
        for aid in dict.fromkeys(
            [e["id"] for e in suite_entries]
            + list_llm_agents_in_db(store, set(suite_by_id), excluded_ids=alias_ids)
        )
        if not _is_excluded_db_agent(aid, alias_ids)
    ]

    pricing_map = pricing_models or {}
    table_rows: list[dict[str, Any]] = []
    for agent_id in agent_ids:
        entry = suite_by_id.get(agent_id, {})
        db_agent_id = _tier_db_agent_id(entry, tier, fallback_id=agent_id)
        v1_db_agent_id = _tier_db_agent_id(entry, "v1", fallback_id=agent_id)
        stats = query_tier_stats(store, db_agent_id, opponent_name)
        v1_stats = (
            stats if tier == "v1" else query_tier_stats(store, v1_db_agent_id, V1_OPPONENT_NAME)
        )
        outcome = model_outcomes.get(agent_id, {})
        tier_outcome = (outcome.get(tier) or {}) if isinstance(outcome, dict) else {}

        has_played = stats["total_battles"] > 0
        was_attempted = bool(tier_outcome)
        if not has_played and not was_attempted:
            if tier == "v1" and entry.get("enabled", False):
                pass
            else:
                continue

        tele = _resolve_tier_telemetry(runtime_telemetry, agent_id, db_agent_id, tier)
        cache_ratio = tele.get("cache_hit_ratio")
        status_note = str(tier_outcome.get("status", ""))
        if not status_note:
            if tier == "v2" and has_played:
                if v1_stats["total_battles"] >= 50 and v1_stats["win_rate"] >= promote_threshold:
                    status_note = "Promocionado (v1 >= 50%)"
                else:
                    status_note = f"Evaluado ({HARNESS_VERSION})"
            elif has_played:
                status_note = "Evaluado"
            else:
                status_note = "Pendiente"

        cost_info = compute_api_cost_per_100_games(
            total_battles=stats["total_battles"],
            total_input_tokens=stats["total_input_tokens"],
            total_output_tokens=stats["total_output_tokens"],
            cache_hit_ratio=cache_ratio,
            pricing_entry=pricing_map.get(agent_id),
        )
        table_rows.append(
            {
                "id": agent_id,
                "db_agent_id": db_agent_id,
                "provider": entry.get("provider", "custom"),
                "model": entry.get("model", agent_id),
                "thinking": str(entry.get("thinking", "n/a")),
                "wins": stats["wins"],
                "total_battles": stats["total_battles"],
                "win_rate": stats["win_rate"],
                "avg_margin": stats["avg_margin"],
                "total_turns": stats["total_turns"],
                "avg_latency_ms": stats["avg_latency_ms"],
                "total_fallbacks": stats["total_fallbacks"],
                "fallback_rate": stats["fallback_rate"],
                "total_input_tokens": stats["total_input_tokens"],
                "total_output_tokens": stats["total_output_tokens"],
                "cached_tokens": int(tele.get("cached_tokens", 0) or 0),
                "estimated_cached_tokens": cost_info["estimated_cached_input_tokens"],
                "cache_hit_ratio": cache_ratio,
                "cost_per_100_games_usd": cost_info["cost_per_100_games_usd"],
                "rate_limit_429_count": int(tele.get("rate_limit_429_count", 0) or 0),
                "rate_limit_fatal_count": int(tele.get("rate_limit_fatal_count", 0) or 0),
                "status": status_note,
                "error": tier_outcome.get("error"),
            }
        )

    table_rows.sort(
        key=lambda r: (
            1 if r["total_battles"] > 0 else 0,
            r["win_rate"],
            r["avg_margin"],
            r["total_battles"],
        ),
        reverse=True,
    )
    return table_rows


def _render_tier_table_lines(
    rows: list[dict[str, Any]],
    *,
    section_title: str,
    status_header: str,
    empty_label: str,
) -> list[str]:
    """Render one formatted PokeBench tier Markdown table cleanly without duplication."""
    lines = [
        section_title,
        "",
        f"| Modelo ID | Proveedor | Thinking | Victorias | Win Rate | Margen | Latencia ms/turno | Fallbacks | Cache Hit | Coste est. / 100p | 429 (Fatal / Retry) | {status_header} |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    if not rows:
        lines.append(
            f"| — | — | — | 0/0 | — | — | — | — | — | — | 0 / 0 | {empty_label} |"
        )
        return lines

    for r in rows:
        cache_str = (
            f"{r['cache_hit_ratio'] * 100:.1f}%"
            if r["cache_hit_ratio"] is not None
            else "n/d"
        )
        cost_val = r.get("cost_per_100_games_usd")
        cost_str = f"${cost_val:.2f}" if cost_val is not None else "—"
        fb_str = f"{r['total_fallbacks']} ({r['fallback_rate'] * 100:.2f}%)"
        wr_str = f"**{r['win_rate'] * 100:.1f}%**" if r["total_battles"] > 0 else "—"
        lat_str = f"{r['avg_latency_ms']:.1f}" if r["total_turns"] > 0 else "—"
        margin_str = f"{r['avg_margin']:+.2f}" if r["total_battles"] > 0 else "—"
        rl_str = f"{r['rate_limit_fatal_count']} / {r['rate_limit_429_count']}"
        lines.append(
            f"| `{r['id']}` | `{r['provider']}` | `{r['thinking']}` | "
            f"{r['wins']}/{r['total_battles']} | {wr_str} | {margin_str} | "
            f"{lat_str} | {fb_str} | {cache_str} | {cost_str} | "
            f"{rl_str} | {r['status']} |"
        )
    return lines


def render_leaderboard_markdown(report: dict[str, Any]) -> str:
    """Render the official PokeBench 3-table Markdown leaderboard (`docs/llm_leaderboard.md`)."""
    generated = report.get("generated_at_utc", "")
    elo_rows = report.get("unified_elo", [])
    v1_rows = report.get("gen1_bench_v1", [])
    v2_rows = report.get("gen1_bench_v2", [])
    skipped = report.get("skipped_models", [])

    lines: list[str] = [
        "# PokeBench — Leaderboard Oficial (Pokémon Gen 1 Random Battles)",
        "",
        f"- **Última actualización (UTC):** `{generated}`",
        f"- **Harness oficial:** `{report.get('harness_version', HARNESS_VERSION)}` (evaluaciones históricas `gen1-bench-1.0` archivadas en DuckDB y excluidas del ranking)",
        "- **Protocolo y tarifas:** [`benchmarks/protocol.md`](../benchmarks/protocol.md) · [`benchmarks/pricing.json`](../benchmarks/pricing.json) · [Histórico RL v1→v5](v5_ladder_results.md)",
        "",
        "---",
        "",
        "## 1. Leaderboard Oficial PokeBench (Elo Bradley-Terry Unificado)",
        "",
        "| Rank | Agente | Tipo | Thinking | Elo | IC 95% | `v1` WR (vs `heuristic`) | `v2` WR (vs `PokeBench-Ref`) | Latencia (ms/turno) | Cache Hit | Coste API est. / 100p | Margen |",
        "| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in elo_rows:
        v1 = r.get("v1_stats")
        v2 = r.get("v2_stats")
        v1_str = (
            f"{v1['win_rate'] * 100:.1f}% ({v1['wins']}/{v1['total_battles']})"
            if v1 and v1["total_battles"] > 0
            else "—"
        )
        v2_str = (
            f"{v2['win_rate'] * 100:.1f}% ({v2['wins']}/{v2['total_battles']})"
            if v2 and v2["total_battles"] > 0
            else "—"
        )
        lat_val = r.get("avg_latency_ms")
        lat_str = f"{lat_val:.1f}" if lat_val is not None else "—"
        cache_val = r.get("cache_hit_ratio")
        cache_str = f"{cache_val * 100:.1f}%" if cache_val is not None else "n/d"
        cost_val = r.get("cost_per_100_games_usd")
        cost_str = f"**${cost_val:.2f}**" if cost_val is not None else "—"
        agent_label = (
            f"**`{r['agent']}`**"
            if r["agent"] == REF_AGENT_DISPLAY_NAME
            else f"`{r['agent']}`"
        )
        lines.append(
            f"| {r['rank']} | {agent_label} | {r['kind']} | `{r.get('thinking', '—')}` | **{r['elo']:.1f}** | "
            f"`[{r['ci_low']:.1f}, {r['ci_high']:.1f}]` | {v1_str} | {v2_str} | "
            f"{lat_str} | {cache_str} | {cost_str} | {r['avg_margin']:+.2f} |"
        )

    lines.extend(["", "---", ""])
    lines.extend(
        _render_tier_table_lines(
            v1_rows,
            section_title="## 2. `PokeBench v1` — Standard Tier (`50` partidas vs `heuristic`, 1500.0 Elo)",
            status_header="Estado",
            empty_label="Sin partidas `v1` todavía",
        )
    )
    lines.extend(["", "---", ""])
    lines.extend(
        _render_tier_table_lines(
            v2_rows,
            section_title="## 3. `PokeBench v2` — Hard Tier (`50` partidas vs `PokeBench-Ref`, 107k params · 442 KB)",
            status_header="Estado / Promoción",
            empty_label="Sin partidas `v2` todavía",
        )
    )

    if skipped:
        lines.extend(["", "---", "", "## 4. Incidencias / Modelos Omitidos en Pre-flight o Ejecución", ""])
        for item in skipped:
            lines.append(f"- `{item['id']}` ({item.get('stage', 'preflight')}): {item.get('reason', '')}")

    lines.append("")
    return "\n".join(lines)


def write_report_and_leaderboard(
    *,
    store: MetricsStore,
    suite_entries: list[dict[str, Any]],
    elo_base_path: str | Path,
    report_out: str | Path,
    leaderboard_out: str | Path,
    runtime_telemetry: dict[str, dict[str, dict[str, Any]]],
    model_outcomes: dict[str, dict[str, Any]],
    skipped_models: list[dict[str, Any]],
    promote_threshold: float,
    pricing_path: str | Path | None = DEFAULT_PRICING_PATH,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Recompute unified Elo and atomically persist report JSON + Markdown leaderboard."""
    pricing_models = load_pricing_config(pricing_path)
    unified_elo = compute_unified_elo(
        store=store,
        elo_base_path=elo_base_path,
        suite_entries=suite_entries,
        runtime_telemetry=runtime_telemetry,
        pricing_models=pricing_models,
        n_bootstrap=n_bootstrap,
    )
    gen1_v1 = build_tier_table_rows(
        store=store,
        suite_entries=suite_entries,
        runtime_telemetry=runtime_telemetry,
        tier="v1",
        model_outcomes=model_outcomes,
        promote_threshold=promote_threshold,
        pricing_models=pricing_models,
    )
    gen1_v2 = build_tier_table_rows(
        store=store,
        suite_entries=suite_entries,
        runtime_telemetry=runtime_telemetry,
        tier="v2",
        model_outcomes=model_outcomes,
        promote_threshold=promote_threshold,
        pricing_models=pricing_models,
    )

    report: dict[str, Any] = {
        "generated_at_utc": _utc_now_iso(),
        "benchmark_name": "PokeBench",
        "reference_agent": {
            "display_name": REF_AGENT_DISPLAY_NAME,
            "db_agent": V2_OPPONENT_NAME,
            "model_ref": "models/nn_v5_tiny.pt",
            "params": 107336,
            "size_kb": 442,
        },
        "harness_version": HARNESS_VERSION,
        "promote_threshold": promote_threshold,
        "unified_elo": unified_elo,
        "gen1_bench_v1": gen1_v1,
        "gen1_bench_v2": gen1_v2,
        "model_outcomes": model_outcomes,
        "runtime_telemetry": runtime_telemetry,
        "skipped_models": skipped_models,
    }

    report_path = Path(report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    leaderboard_path = Path(leaderboard_out)
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_path.write_text(render_leaderboard_markdown(report), encoding="utf-8")
    return report


async def run_suite_async(
    *,
    suite_path: str | Path = DEFAULT_SUITE_PATH,
    pricing_path: str | Path | None = DEFAULT_PRICING_PATH,
    tier: str = "auto",
    only: str | None = None,
    games_override: int | None = None,
    promote_threshold: float | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    elo_base_path: str | Path = DEFAULT_ELO_BASE_PATH,
    port: str = "8001",
    report_out: str | Path = DEFAULT_REPORT_PATH,
    leaderboard_out: str | Path = DEFAULT_LEADERBOARD_PATH,
    leaderboard_only: bool = False,
    skip_preflight: bool = False,
    battle_timeout: float = 1200.0,
    n_bootstrap: int = 1000,
    preflight_fn: Callable[[dict[str, Any]], tuple[bool, dict[str, Any]]] = run_preflight,
    tier_runner_fn: Callable[..., Any] = run_tier_battles,
) -> dict[str, Any]:
    """Execute the configured PokeBench v1/v2 LLM suite or regenerate leaderboards."""
    only_ids = (
        {part.strip() for part in only.split(",") if part.strip()}
        if only is not None and only.strip()
        else None
    )
    meta, all_entries, selected_entries = load_suite_config(suite_path, only_ids=only_ids)
    resolved_threshold = (
        float(promote_threshold)
        if promote_threshold is not None
        else float(meta.get("promote_threshold", 0.50))
    )
    battle_format = str(meta.get("battle_format", "gen1randombattle"))

    runtime_telemetry = _load_previous_telemetry(report_out)
    model_outcomes: dict[str, dict[str, Any]] = {}
    skipped_models: list[dict[str, Any]] = []

    with MetricsStore(db_path) as store:
        if leaderboard_only:
            return write_report_and_leaderboard(
                store=store,
                suite_entries=all_entries,
                elo_base_path=elo_base_path,
                report_out=report_out,
                leaderboard_out=leaderboard_out,
                runtime_telemetry=runtime_telemetry,
                model_outcomes=model_outcomes,
                skipped_models=skipped_models,
                promote_threshold=resolved_threshold,
                pricing_path=pricing_path,
                n_bootstrap=n_bootstrap,
            )

        for entry in selected_entries:
            agent_id = entry["id"]
            v1_db_id = _tier_db_agent_id(entry, "v1", fallback_id=agent_id)
            v2_db_id = _tier_db_agent_id(entry, "v2", fallback_id=agent_id)
            target_games = int(
                games_override if games_override is not None else entry["games_per_tier"]
            )
            entry_tier = entry["tier"]
            model_outcomes[agent_id] = {}
            runtime_telemetry.setdefault(agent_id, {})

            v1_before = query_tier_stats(store, v1_db_id, V1_OPPONENT_NAME)
            v2_before = query_tier_stats(store, v2_db_id, V2_OPPONENT_NAME)

            need_v1 = should_run_v1(tier, entry_tier) and v1_before["total_battles"] < target_games
            preview_v2, preview_v2_reason = should_run_v2(
                cli_tier=tier,
                entry_tier=entry_tier,
                v1_stats=v1_before,
                v2_stats=v2_before,
                target_games=target_games,
                promote_threshold=resolved_threshold,
            )
            might_need_llm_calls = need_v1 or preview_v2 or (
                tier == "auto" and entry_tier == "auto" and should_run_v1(tier, entry_tier)
                and v1_before["total_battles"] < target_games
            )

            if not skip_preflight and might_need_llm_calls:
                ok_pf, pf_info = preflight_fn(entry)
                model_outcomes[agent_id]["preflight"] = pf_info
                if not ok_pf:
                    reason = str(pf_info.get("error", "Pre-flight check failed"))
                    logger.warning("[%s] Skipping due to pre-flight failure: %s", agent_id, reason)
                    skipped_models.append(
                        {"id": agent_id, "stage": "preflight", "reason": reason}
                    )
                    if need_v1:
                        model_outcomes[agent_id]["v1"] = {
                            "status": "skipped_preflight",
                            "error": reason,
                        }
                    if preview_v2:
                        model_outcomes[agent_id]["v2"] = {
                            "status": "skipped_preflight",
                            "error": reason,
                        }
                    write_report_and_leaderboard(
                        store=store,
                        suite_entries=all_entries,
                        elo_base_path=elo_base_path,
                        report_out=report_out,
                        leaderboard_out=leaderboard_out,
                        runtime_telemetry=runtime_telemetry,
                        model_outcomes=model_outcomes,
                        skipped_models=skipped_models,
                        promote_threshold=resolved_threshold,
                        pricing_path=pricing_path,
                        n_bootstrap=n_bootstrap,
                    )
                    continue

            v1_aborted = False
            if should_run_v1(tier, entry_tier):
                missing_v1 = max(0, target_games - v1_before["total_battles"])
                print(
                    f"\n=== [{agent_id}] PokeBench v1 vs {V1_OPPONENT_NAME}: "
                    f"existing={v1_before['total_battles']}/{target_games}, missing={missing_v1} ===",
                    flush=True,
                )
                v1_res = await tier_runner_fn(
                    entry=entry,
                    tier="v1",
                    missing_games=missing_v1,
                    target_games=target_games,
                    store=store,
                    port=port,
                    battle_format=battle_format,
                    battle_timeout=battle_timeout,
                )
                model_outcomes[agent_id]["v1"] = v1_res
                runtime_telemetry[agent_id]["v1"] = _merge_runtime_telemetry(
                    _resolve_tier_telemetry(runtime_telemetry, agent_id, v1_db_id, "v1"),
                    v1_res,
                )
                if v1_res["status"] == "aborted":
                    v1_aborted = True
                    skipped_models.append(
                        {
                            "id": agent_id,
                            "stage": "v1",
                            "reason": str(v1_res.get("error") or "Aborted after consecutive failures"),
                        }
                    )

            v1_after = query_tier_stats(store, v1_db_id, V1_OPPONENT_NAME)
            v2_after_check = query_tier_stats(store, v2_db_id, V2_OPPONENT_NAME)
            run_v2, v2_reason = should_run_v2(
                cli_tier=tier,
                entry_tier=entry_tier,
                v1_stats=v1_after,
                v2_stats=v2_after_check,
                target_games=target_games,
                promote_threshold=resolved_threshold,
            )

            if v1_aborted and v2_after_check["total_battles"] < target_games:
                run_v2 = False
                v2_reason = "skipped_after_v1_abort"

            if run_v2:
                missing_v2 = max(0, target_games - v2_after_check["total_battles"])
                print(
                    f"\n=== [{agent_id}] PokeBench v2 vs {REF_AGENT_DISPLAY_NAME} ({v2_reason}): "
                    f"existing={v2_after_check['total_battles']}/{target_games}, missing={missing_v2} ===",
                    flush=True,
                )
                v2_res = await tier_runner_fn(
                    entry=entry,
                    tier="v2",
                    missing_games=missing_v2,
                    target_games=target_games,
                    store=store,
                    port=port,
                    battle_format=battle_format,
                    battle_timeout=battle_timeout,
                )
                if v2_res["status"] == "complete" and v2_reason.startswith("promoted_"):
                    v2_res["status"] = "Promocionado (v1 >= 50%)"
                model_outcomes[agent_id]["v2"] = v2_res
                runtime_telemetry[agent_id]["v2"] = _merge_runtime_telemetry(
                    _resolve_tier_telemetry(runtime_telemetry, agent_id, v2_db_id, "v2"),
                    v2_res,
                )
                if v2_res["status"] == "aborted":
                    skipped_models.append(
                        {
                            "id": agent_id,
                            "stage": "v2",
                            "reason": str(v2_res.get("error") or "Aborted after consecutive failures"),
                        }
                    )
            else:
                model_outcomes[agent_id]["v2"] = {
                    "status": (
                        "already_complete"
                        if v2_reason == "already_complete"
                        else (
                            f"No promocionado (v1 {v1_after['win_rate'] * 100:.1f}% < {resolved_threshold * 100:.0f}%)"
                            if v2_reason.startswith("not_promoted_")
                            else v2_reason
                        )
                    ),
                    "games_played_now": 0,
                }
                if v2_reason == "already_complete":
                    print(
                        f"=== [{agent_id}] PokeBench v2 ya completo "
                        f"({v2_after_check['total_battles']}/{target_games}); 0 repetidas ===",
                        flush=True,
                    )
                else:
                    print(f"=== [{agent_id}] PokeBench v2 omitido ({v2_reason}) ===", flush=True)

            write_report_and_leaderboard(
                store=store,
                suite_entries=all_entries,
                elo_base_path=elo_base_path,
                report_out=report_out,
                leaderboard_out=leaderboard_out,
                runtime_telemetry=runtime_telemetry,
                model_outcomes=model_outcomes,
                skipped_models=skipped_models,
                promote_threshold=resolved_threshold,
                pricing_path=pricing_path,
                n_bootstrap=n_bootstrap,
            )

        return write_report_and_leaderboard(
            store=store,
            suite_entries=all_entries,
            elo_base_path=elo_base_path,
            report_out=report_out,
            leaderboard_out=leaderboard_out,
            runtime_telemetry=runtime_telemetry,
            model_outcomes=model_outcomes,
            skipped_models=skipped_models,
            promote_threshold=resolved_threshold,
            pricing_path=pricing_path,
            n_bootstrap=n_bootstrap,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the declarative Gen1-Bench LLM suite runner."""
    parser = argparse.ArgumentParser(
        description="Run the reproducible Gen1-Bench v1/v2 LLM suite and publish unified Elo."
    )
    parser.add_argument(
        "--suite",
        type=str,
        default=str(DEFAULT_SUITE_PATH),
        help="Path to declarative llm_suite.json (default: benchmarks/llm_suite.json).",
    )
    parser.add_argument(
        "--pricing",
        type=str,
        default=str(DEFAULT_PRICING_PATH),
        help="Path to standard commercial API pricing JSON (default: benchmarks/pricing.json).",
    )
    parser.add_argument(
        "--tier",
        choices=["v1", "v2", "both", "auto"],
        default="auto",
        help="Execution tier mode: v1, v2, both, or auto (promote >= threshold).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of model IDs to run (also allows disabled entries).",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=50,
        help="Target battles per tier (default: 50).",
    )
    parser.add_argument(
        "--promote-threshold",
        type=float,
        default=0.50,
        help="Minimum v1 win rate in [0, 1] required for automatic promotion to v2 (default: 0.50).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DEFAULT_DB_PATH),
        help="Path to DuckDB store (default: data/benchmark.duckdb).",
    )
    parser.add_argument(
        "--elo-base",
        type=str,
        default=str(DEFAULT_ELO_BASE_PATH),
        help="Path to base RL pairwise tournament JSON (default: data/elo_tournament_v5_final.json).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SHOWDOWN_PORT", "8001"),
        help="Local Pokémon Showdown websocket port (default: SHOWDOWN_PORT or 8001).",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=str(DEFAULT_REPORT_PATH),
        help="Output JSON report path (default: data/llm_suite_report.json).",
    )
    parser.add_argument(
        "--leaderboard-out",
        type=str,
        default=str(DEFAULT_LEADERBOARD_PATH),
        help="Output Markdown leaderboard path (default: docs/llm_leaderboard.md).",
    )
    parser.add_argument(
        "--leaderboard-only",
        action="store_true",
        help="Skip running battles and regenerate unified Elo JSON/Markdown from DuckDB.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip 1-call JSON pre-flight probe before launching battles.",
    )
    parser.add_argument(
        "--battle-timeout",
        type=float,
        default=1200.0,
        help="Per-battle timeout in seconds (default: 1200.0).",
    )

    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be >= 1.")
    if not (0.0 <= args.promote_threshold <= 1.0):
        parser.error("--promote-threshold must be between 0.0 and 1.0.")
    if args.battle_timeout <= 0.0:
        parser.error("--battle-timeout must be > 0.")
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    load_dotenv()
    args = parse_args(argv)

    report = asyncio.run(
        run_suite_async(
            suite_path=args.suite,
            pricing_path=args.pricing,
            tier=args.tier,
            only=args.only,
            games_override=args.games,
            promote_threshold=args.promote_threshold,
            db_path=args.db,
            elo_base_path=args.elo_base,
            port=args.port,
            report_out=args.report_out,
            leaderboard_out=args.leaderboard_out,
            leaderboard_only=args.leaderboard_only,
            skip_preflight=args.skip_preflight,
            battle_timeout=args.battle_timeout,
        )
    )
    print(
        f"Leaderboard publicado en {args.leaderboard_out} y reporte en {args.report_out} "
        f"({len(report.get('unified_elo', []))} agentes en Elo unificado).",
        flush=True,
    )


if __name__ == "__main__":
    main()
