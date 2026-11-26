"""SQLite-backed alert outbox and audit log.

The store is local by design (``data/local/alerts.db``, git-ignored).  It records
alert transitions and every privileged action so the demo has a real, inspectable
trail rather than mock rows.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import LOCAL_DIR

DB_PATH = LOCAL_DIR / "alerts.db"


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(path: Path = DB_PATH) -> None:
    with connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                motor_id TEXT NOT NULL,
                level TEXT NOT NULL,
                probability REAL NOT NULL,
                tick INTEGER NOT NULL,
                opened_at TEXT NOT NULL,
                closed_at TEXT,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                acknowledged_by TEXT
            );
            CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now(UTC).isoformat()


def open_alert(
    motor_id: str,
    level: str,
    probability: float,
    tick: int,
    actor: str = "system",
    role: str = "system",
    path: Path = DB_PATH,
) -> int:
    init_db(path)
    with connect(path) as connection:
        cursor = connection.execute(
            "INSERT INTO alerts (motor_id, level, probability, tick, opened_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (motor_id, level, probability, tick, _now()),
        )
        alert_id = int(cursor.lastrowid)
        connection.execute(
            "INSERT INTO audit (timestamp, actor, role, action) VALUES (?, ?, ?, ?)",
            (
                _now(),
                actor,
                role,
                f"opened {level} alert for {motor_id} (score {probability:.3f})",
            ),
        )
    return alert_id


def acknowledge_alert(
    alert_id: int,
    actor: str,
    role: str,
    path: Path = DB_PATH,
) -> bool:
    init_db(path)
    with connect(path) as connection:
        cursor = connection.execute(
            "UPDATE alerts SET acknowledged = 1, acknowledged_by = ? "
            "WHERE id = ? AND acknowledged = 0",
            (actor, alert_id),
        )
        changed = cursor.rowcount > 0
        if changed:
            connection.execute(
                "INSERT INTO audit (timestamp, actor, role, action) VALUES (?, ?, ?, ?)",
                (_now(), actor, role, f"acknowledged alert {alert_id}"),
            )
    return changed


def close_alert(
    motor_id: str,
    actor: str = "system",
    role: str = "system",
    path: Path = DB_PATH,
) -> int:
    init_db(path)
    with connect(path) as connection:
        cursor = connection.execute(
            "UPDATE alerts SET closed_at = ? "
            "WHERE motor_id = ? AND closed_at IS NULL",
            (_now(), motor_id),
        )
        count = cursor.rowcount
        if count:
            connection.execute(
                "INSERT INTO audit (timestamp, actor, role, action) VALUES (?, ?, ?, ?)",
                (_now(), actor, role, f"closed {count} alert(s) for {motor_id}"),
            )
    return count


def list_alerts(path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(path)
    with connect(path) as connection:
        rows = connection.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT 200"
        ).fetchall()
    return [dict(row) for row in rows]


def list_audit(path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(path)
    with connect(path) as connection:
        rows = connection.execute(
            "SELECT * FROM audit ORDER BY id DESC LIMIT 200"
        ).fetchall()
    return [dict(row) for row in rows]


def ack_stats(path: Path = DB_PATH) -> dict[str, int]:
    init_db(path)
    with connect(path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total, SUM(acknowledged) AS acked, "
            "SUM(CASE WHEN closed_at IS NOT NULL THEN 1 ELSE 0 END) AS closed "
            "FROM alerts"
        ).fetchone()
    return {
        "total": int(row["total"]),
        "acknowledged": int(row["acked"] or 0),
        "closed": int(row["closed"] or 0),
    }
