import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.shared.nims_db import DEFAULT_NAP_CONTAINER, splitter_from_label

DB_PATH = PROJECT_ROOT / "test_nims.db"


def main():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("DROP TABLE IF EXISTS nims_ports;")
    cur.execute(
        """
        CREATE TABLE nims_ports (
            nap_container TEXT NOT NULL,      -- e.g., "ACC001 LP1 NP1-3"
            splitter TEXT NOT NULL,           -- e.g., "ACC001 LP1 NP1" for NP1_Px
            port_label TEXT NOT NULL,         -- e.g., "NP2_P5"
            port_number INTEGER NOT NULL,     -- 1..24
            splitter_output_suffix TEXT NOT NULL DEFAULT 'O',
            port_status TEXT NOT NULL,        -- ACTIVE | RESERVED | AVAILABLE
            account_number TEXT,
            client_name TEXT,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (nap_container, port_label)
        );
        """
    )

    rows = []
    port_number = 1

    # ---------- NP1 ----------
    for p in range(1, 9):
        label = f"NP1_P{p}"
        if p <= 4:
            status = "ACTIVE"
            acct = f"ACCT-100{p}"
            name = f"Client NP1-{p}"
        elif p == 5:
            status = "RESERVED"
            acct = None
            name = None
        else:
            status = "AVAILABLE"
            acct = None
            name = None

        rows.append((DEFAULT_NAP_CONTAINER, splitter_from_label(DEFAULT_NAP_CONTAINER, label), label, port_number, "O", status, acct, name))
        port_number += 1

    # ---------- NP2 ----------
    for p in range(1, 9):
        label = f"NP2_P{p}"
        if p in (2, 6):
            status = "ACTIVE"
            acct = f"ACCT-200{p}"
            name = f"Client NP2-{p}"
        else:
            status = "AVAILABLE"
            acct = None
            name = None

        rows.append((DEFAULT_NAP_CONTAINER, splitter_from_label(DEFAULT_NAP_CONTAINER, label), label, port_number, "O", status, acct, name))
        port_number += 1

    # ---------- NP3 ----------
    for p in range(1, 9):
        label = f"NP3_P{p}"
        if p == 8:
            status = "ACTIVE"
            acct = "ACCT-308"
            name = "Client NP3-8"
        elif p == 4:
            status = "RESERVED"
            acct = None
            name = None
        else:
            status = "AVAILABLE"
            acct = None
            name = None

        rows.append((DEFAULT_NAP_CONTAINER, splitter_from_label(DEFAULT_NAP_CONTAINER, label), label, port_number, "O", status, acct, name))
        port_number += 1

    cur.executemany(
        """
        INSERT INTO nims_ports
        (nap_container, splitter, port_label, port_number, splitter_output_suffix,
         port_status, account_number, client_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        rows,
    )

    con.commit()
    con.close()

    print(f"[OK] Created test NIMS DB with {len(rows)} ports (24 total)")
    print(f"[NAP Container] {DEFAULT_NAP_CONTAINER}")
    print(f"[Splitter examples] NP1_P1 -> ACC001 LP1 NP1, NP3_P2 -> ACC001 LP1 NP3")
    print(f"[DB] {DB_PATH.resolve()}")


if __name__ == "__main__":
    main()
