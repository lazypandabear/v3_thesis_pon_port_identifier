"""Shared SQLite helpers for NIMS/provisioning microservices.

Prototype scope: local SQLite database used by the MSIT NAP/PON thesis app.
Production deployment should replace this with the approved NIMS API/database.

Current NIMS naming model:
- nap_container: the physical NAP container range, e.g. "ACC001 LP1 NP1-3".
- splitter: the specific splitter inside the container, derived from the port label,
  e.g. NP1_P1 -> "ACC001 LP1 NP1", NP3_P2 -> "ACC001 LP1 NP3".

The HTTP/mobile API still accepts the legacy name `nap_code` as an alias for
`nap_container` so older app screens and scripts keep working while the database
uses the clearer thesis terminology.
"""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "test_nims.db"
DEFAULT_NAP_CONTAINER = "ACC001 LP1 NP1-3"
LEGACY_NAP_CODE = "ACC001 LP1 NP1"


def get_db_path() -> Path:
    return Path(os.environ.get("NIMS_DB_PATH", str(DEFAULT_DB_PATH))).expanduser().resolve()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        ensure_schema(con)
        yield con
        con.commit()
    finally:
        con.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_container(value: str | None) -> str:
    """Normalize legacy/single-splitter NAP code to the current container label."""
    text = (value or "").strip()
    if not text:
        return ""
    if text == LEGACY_NAP_CODE:
        return DEFAULT_NAP_CONTAINER
    return text


def splitter_number_from_label(port_label: str) -> int:
    match = re.match(r"^NP(\d+)_P\d+$", (port_label or "").strip().upper())
    if not match:
        raise ValueError("port_label must use NPx_Py format, e.g. NP1_P1")
    return int(match.group(1))


def splitter_from_label(nap_container: str, port_label: str) -> str:
    """Return splitter value aligned with a label.

    Example: nap_container="ACC001 LP1 NP1-3", port_label="NP3_P2"
    -> "ACC001 LP1 NP3".
    """
    splitter_no = splitter_number_from_label(port_label)
    container = normalize_container(nap_container)
    parts = container.split()
    if parts and re.match(r"^NP\d+(?:-\d+)?$", parts[-1], flags=re.IGNORECASE):
        parts[-1] = f"NP{splitter_no}"
        return " ".join(parts)
    return f"{container} NP{splitter_no}"


def _table_columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info({table})").fetchall()]


def _copy_existing_nims_rows(con: sqlite3.Connection, source_table: str, source_cols: list[str]) -> None:
    rows = con.execute(f"SELECT * FROM {source_table}").fetchall()
    for row in rows:
        old = dict(row)
        port_label = str(old.get("port_label") or "").strip().upper()
        nap_container = normalize_container(old.get("nap_container") or old.get("nap_code")) or DEFAULT_NAP_CONTAINER
        splitter = str(old.get("splitter") or splitter_from_label(nap_container, port_label))
        con.execute(
            """
            INSERT OR REPLACE INTO nims_ports
                (nap_container, splitter, port_label, port_number, splitter_output_suffix,
                 port_status, account_number, client_name, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                nap_container,
                splitter,
                port_label,
                int(old.get("port_number") or 0),
                old.get("splitter_output_suffix") or "O",
                old.get("port_status") or "AVAILABLE",
                old.get("account_number"),
                old.get("client_name"),
                old.get("updated_at") or utc_now(),
            ),
        )


def _ensure_nims_ports_schema(con: sqlite3.Connection) -> None:
    existing = _table_columns(con, "nims_ports")
    needs_rebuild = bool(existing) and (
        "nap_container" not in existing
        or "splitter" not in existing
        or "nap_code" in existing
    )
    if needs_rebuild:
        con.execute("ALTER TABLE nims_ports RENAME TO nims_ports_legacy")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS nims_ports (
            nap_container TEXT NOT NULL,
            splitter TEXT NOT NULL,
            port_label TEXT NOT NULL,
            port_number INTEGER NOT NULL,
            splitter_output_suffix TEXT NOT NULL DEFAULT 'O',
            port_status TEXT NOT NULL,
            account_number TEXT,
            client_name TEXT,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (nap_container, port_label)
        );
        """
    )

    if needs_rebuild:
        _copy_existing_nims_rows(con, "nims_ports_legacy", _table_columns(con, "nims_ports_legacy"))
        con.execute("DROP TABLE nims_ports_legacy")


def _ensure_provisioning_jobs_schema(con: sqlite3.Connection) -> None:
    existing = _table_columns(con, "provisioning_jobs")
    needs_rebuild = bool(existing) and ("nap_container" not in existing or "nap_code" in existing)
    if needs_rebuild:
        con.execute("ALTER TABLE provisioning_jobs RENAME TO provisioning_jobs_legacy")

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS provisioning_jobs (
            job_id TEXT PRIMARY KEY,
            nap_container TEXT NOT NULL,
            requested_port_label TEXT,
            assigned_port_label TEXT,
            subscriber_account_number TEXT NOT NULL,
            subscriber_name TEXT,
            technician_name TEXT,
            job_status TEXT NOT NULL DEFAULT 'OPEN',
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )

    if needs_rebuild:
        rows = con.execute("SELECT * FROM provisioning_jobs_legacy").fetchall()
        for row in rows:
            old = dict(row)
            con.execute(
                """
                INSERT OR REPLACE INTO provisioning_jobs
                    (job_id, nap_container, requested_port_label, assigned_port_label,
                     subscriber_account_number, subscriber_name, technician_name,
                     job_status, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    old.get("job_id"),
                    normalize_container(old.get("nap_container") or old.get("nap_code")) or DEFAULT_NAP_CONTAINER,
                    old.get("requested_port_label"),
                    old.get("assigned_port_label"),
                    old.get("subscriber_account_number"),
                    old.get("subscriber_name"),
                    old.get("technician_name"),
                    old.get("job_status") or "OPEN",
                    old.get("notes"),
                    old.get("created_at") or utc_now(),
                    old.get("updated_at") or utc_now(),
                ),
            )
        con.execute("DROP TABLE provisioning_jobs_legacy")


def ensure_schema(con: sqlite3.Connection) -> None:
    _ensure_nims_ports_schema(con)
    _ensure_provisioning_jobs_schema(con)


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    # Backward-compatible API alias. The physical DB column is nap_container.
    if "nap_container" in data and "nap_code" not in data:
        data["nap_code"] = data["nap_container"]
    if "nap_code" in data and "nap_container" not in data:
        data["nap_container"] = data["nap_code"]
    return data


def port_number_to_label(port_number: int) -> str:
    if port_number < 1 or port_number > 24:
        raise ValueError("port_number must be 1..24")
    splitter = ((port_number - 1) // 8) + 1
    port = ((port_number - 1) % 8) + 1
    return f"NP{splitter}_P{port}"


def normalize_status(status: str) -> str:
    value = (status or "").strip().upper()
    if value not in {"ACTIVE", "RESERVED", "AVAILABLE"}:
        raise ValueError("port_status must be ACTIVE, RESERVED, or AVAILABLE")
    return value


def next_available_port(con: sqlite3.Connection, nap_container: str, after_port_number: int = 0) -> dict[str, Any] | None:
    container = normalize_container(nap_container)
    row = con.execute(
        """
        SELECT * FROM nims_ports
        WHERE nap_container = ? AND port_status = 'AVAILABLE' AND port_number > ?
        ORDER BY port_number ASC
        LIMIT 1;
        """,
        (container, after_port_number),
    ).fetchone()
    if row is None:
        row = con.execute(
            """
            SELECT * FROM nims_ports
            WHERE nap_container = ? AND port_status = 'AVAILABLE'
            ORDER BY port_number ASC
            LIMIT 1;
            """,
            (container,),
        ).fetchone()
    return row_to_dict(row)
