"""DuckDB-backed persistence for battle and turn metrics."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any

import duckdb


def _utc_now_naive() -> datetime:
    """Return current UTC time as a naive datetime for DuckDB TIMESTAMP."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _normalize_timestamp(dt: datetime | None, default: datetime) -> datetime:
    """Normalize an optional datetime to naive UTC."""
    if dt is None:
        return default
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


class MetricsStore:
    """DuckDB store for battle outcomes and per-turn agent metrics."""

    def __init__(self, db_path: str | Path = "data/metrics.duckdb") -> None:
        path_str = str(db_path)
        if path_str != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn: duckdb.DuckDBPyConnection | None = duckdb.connect(path_str)
        self._init_tables()

    def _require_conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            raise RuntimeError("MetricsStore connection is closed.")
        return self._conn

    def _init_tables(self) -> None:
        conn = self._require_conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS battles (
                battle_id VARCHAR PRIMARY KEY,
                agent_name VARCHAR,
                opponent_name VARCHAR,
                won BOOLEAN,
                total_turns INTEGER,
                my_remaining_pokemon INTEGER,
                opponent_remaining_pokemon INTEGER,
                started_at TIMESTAMP,
                finished_at TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                battle_id VARCHAR,
                turn_number INTEGER,
                agent_name VARCHAR,
                chosen_action VARCHAR,
                latency_ms DOUBLE,
                retries INTEGER,
                used_fallback BOOLEAN,
                input_tokens INTEGER,
                output_tokens INTEGER
            )
            """
        )

    def log_turn(
        self,
        battle_id: str,
        turn_number: int,
        agent_name: str,
        chosen_action: str,
        latency_ms: float = 0.0,
        retries: int = 0,
        used_fallback: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Insert a single turn metric record."""
        conn = self._require_conn()
        conn.execute(
            """
            INSERT INTO turns (
                battle_id,
                turn_number,
                agent_name,
                chosen_action,
                latency_ms,
                retries,
                used_fallback,
                input_tokens,
                output_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                battle_id,
                turn_number,
                agent_name,
                chosen_action,
                latency_ms,
                retries,
                used_fallback,
                input_tokens,
                output_tokens,
            ],
        )

    def log_battle(
        self,
        battle_id: str,
        agent_name: str,
        opponent_name: str,
        won: bool,
        total_turns: int,
        my_remaining_pokemon: int,
        opponent_remaining_pokemon: int,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
    ) -> None:
        """Insert or replace a battle summary record."""
        conn = self._require_conn()
        now_utc = _utc_now_naive()
        resolved_finished = _normalize_timestamp(finished_at, now_utc)
        resolved_started = _normalize_timestamp(started_at, resolved_finished)

        conn.execute(
            """
            INSERT OR REPLACE INTO battles (
                battle_id,
                agent_name,
                opponent_name,
                won,
                total_turns,
                my_remaining_pokemon,
                opponent_remaining_pokemon,
                started_at,
                finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                battle_id,
                agent_name,
                opponent_name,
                won,
                total_turns,
                my_remaining_pokemon,
                opponent_remaining_pokemon,
                resolved_started,
                resolved_finished,
            ],
        )

    def get_agent_summary(self, agent_name: str) -> dict[str, Any]:
        """Compute aggregated battle and turn metrics for an agent."""
        conn = self._require_conn()

        battle_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_battles,
                COALESCE(SUM(CASE WHEN won THEN 1 ELSE 0 END), 0) AS wins,
                COALESCE(AVG(my_remaining_pokemon - opponent_remaining_pokemon), 0.0) AS avg_remaining_diff
            FROM battles
            WHERE agent_name = ?
            """,
            [agent_name],
        ).fetchone()

        turn_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_turns,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COALESCE(SUM(CASE WHEN used_fallback THEN 1 ELSE 0 END), 0) AS total_fallbacks
            FROM turns
            WHERE agent_name = ?
            """,
            [agent_name],
        ).fetchone()

        total_battles = int(battle_row[0]) if battle_row else 0
        wins = int(battle_row[1]) if battle_row else 0
        win_rate = float(wins / total_battles) if total_battles > 0 else 0.0
        avg_remaining_diff = float(battle_row[2]) if battle_row and total_battles > 0 else 0.0

        total_turns = int(turn_row[0]) if turn_row else 0
        avg_latency_ms = float(turn_row[1]) if turn_row and total_turns > 0 else 0.0
        total_fallbacks = int(turn_row[2]) if turn_row and total_turns > 0 else 0

        return {
            "agent_name": agent_name,
            "total_battles": total_battles,
            "wins": wins,
            "win_rate": win_rate,
            "avg_remaining_diff": avg_remaining_diff,
            "total_turns": total_turns,
            "avg_latency_ms": avg_latency_ms,
            "total_fallbacks": total_fallbacks,
        }

    def get_leaderboard(self, opponent_name: str | None = None) -> list[dict[str, Any]]:
        """Return aggregated leaderboard rows grouped by (agent_name, opponent_name)."""
        conn = self._require_conn()

        if opponent_name is not None:
            battle_where = "WHERE opponent_name = ?"
            turn_where = "WHERE b.opponent_name = ?"
            params: list[Any] = [opponent_name, opponent_name]
        else:
            battle_where = ""
            turn_where = ""
            params = []

        rows = conn.execute(
            f"""
            WITH battle_stats AS (
                SELECT
                    agent_name,
                    opponent_name,
                    COUNT(*) AS total_battles,
                    COALESCE(SUM(CASE WHEN won THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(AVG(CASE WHEN won THEN 1.0 ELSE 0.0 END), 0.0) AS win_rate,
                    COALESCE(AVG(my_remaining_pokemon - opponent_remaining_pokemon), 0.0) AS avg_remaining_diff
                FROM battles
                {battle_where}
                GROUP BY agent_name, opponent_name
            ),
            turn_stats AS (
                SELECT
                    b.agent_name AS agent_name,
                    b.opponent_name AS opponent_name,
                    COALESCE(AVG(t.latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(t.input_tokens + t.output_tokens), 0.0) AS avg_tokens_per_turn,
                    COALESCE(SUM(CASE WHEN t.used_fallback THEN 1 ELSE 0 END), 0) AS total_fallbacks
                FROM turns t
                INNER JOIN battles b
                    ON t.battle_id = b.battle_id
                    AND t.agent_name = b.agent_name
                {turn_where}
                GROUP BY b.agent_name, b.opponent_name
            )
            SELECT
                bs.agent_name,
                bs.opponent_name,
                bs.total_battles,
                bs.wins,
                bs.win_rate,
                bs.avg_remaining_diff,
                COALESCE(ts.avg_latency_ms, 0.0) AS avg_latency_ms,
                COALESCE(ts.avg_tokens_per_turn, 0.0) AS avg_tokens_per_turn,
                COALESCE(ts.total_fallbacks, 0) AS total_fallbacks
            FROM battle_stats bs
            LEFT JOIN turn_stats ts
                ON bs.agent_name = ts.agent_name
                AND bs.opponent_name = ts.opponent_name
            ORDER BY bs.win_rate DESC, bs.avg_remaining_diff DESC, bs.agent_name ASC
            """,
            params,
        ).fetchall()

        return [
            {
                "agent_name": str(row[0]),
                "opponent_name": str(row[1]),
                "total_battles": int(row[2]),
                "wins": int(row[3]),
                "win_rate": float(row[4]),
                "avg_remaining_diff": float(row[5]),
                "avg_latency_ms": float(row[6]),
                "avg_tokens_per_turn": float(row[7]),
                "total_fallbacks": int(row[8]),
            }
            for row in rows
        ]

    def close(self) -> None:
        """Close the DuckDB connection idempotently."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> MetricsStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
