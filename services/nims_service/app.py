#!/usr/bin/env python3
"""NIMS CRUD microservice with a simple server-rendered HTML UI."""

from __future__ import annotations

import html
import json
import re
from typing import Any

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from services.shared.nims_db import (
    connect,
    get_db_path,
    normalize_container,
    normalize_status,
    port_number_to_label,
    row_to_dict,
    splitter_from_label,
)


DEFAULT_BULK_STATUS = "AVAILABLE"
PORTS_PER_SPLITTER = 8


def _json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message}, status_code=status_code)


def _parse_int(value: Any, default: int | None = None) -> int | None:
    if value in (None, ""):
        return default
    return int(value)


def _like_query(value: str) -> str:
    return f"%{value.strip()}%"


def _parse_np_range(nap_container: str) -> tuple[int, int]:
    """Extract splitter range from a NAP container label.

    Examples:
    - ACC001 LP1 NP1-3 -> (1, 3)
    - REL001 LP1 NP1-3 -> (1, 3)
    - ACC001 LP1 NP2 -> (2, 2)
    """
    match = re.search(r"\bNP(\d+)(?:\s*-\s*(\d+))?\b", nap_container, flags=re.IGNORECASE)
    if not match:
        raise ValueError("NAP Container must include an NP range, e.g. ACC001 LP1 NP1-3")
    start = int(match.group(1))
    end = int(match.group(2) or start)
    if start <= 0 or end < start:
        raise ValueError("Invalid NP range. Use a format such as ACC001 LP1 NP1-3")
    return start, end


def _bulk_port_labels(nap_container: str) -> list[tuple[int, str]]:
    """Return sequential port_number + NPx_Py labels for all splitters in the container."""
    start, end = _parse_np_range(nap_container)
    labels: list[tuple[int, str]] = []
    port_number = 1
    for splitter in range(start, end + 1):
        for port in range(1, PORTS_PER_SPLITTER + 1):
            labels.append((port_number, f"NP{splitter}_P{port}"))
            port_number += 1
    return labels


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "service": "nims-service", "db_path": str(get_db_path())})


async def list_ports(request: Request) -> JSONResponse:
    search = normalize_container(
        request.query_params.get("search")
        or request.query_params.get("nap_container")
        or request.query_params.get("nap_code")
    )
    sql = "SELECT * FROM nims_ports"
    params: list[Any] = []
    if search:
        sql += " WHERE nap_container LIKE ? OR splitter LIKE ? OR port_label LIKE ? OR account_number LIKE ? OR client_name LIKE ?"
        params.extend([_like_query(search)] * 5)
    sql += " ORDER BY nap_container, port_number"
    with connect() as con:
        rows = [dict(row) for row in con.execute(sql, params).fetchall()]
    return JSONResponse({"ok": True, "count": len(rows), "ports": rows})


async def get_port(request: Request) -> JSONResponse:
    nap_container = normalize_container(request.path_params["nap_container"])
    port_label = request.path_params["port_label"]
    with connect() as con:
        row = con.execute(
            "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
            (nap_container, port_label),
        ).fetchone()
    if row is None:
        return _json_error("Port not found", 404)
    return JSONResponse({"ok": True, "port": row_to_dict(row)})


async def upsert_port(request: Request) -> JSONResponse:
    data = await request.json()
    nap_container = normalize_container(data.get("nap_container") or data.get("nap_code"))
    port_label = str(data.get("port_label") or "").strip().upper()
    port_number = _parse_int(data.get("port_number"))
    if not nap_container:
        return _json_error("nap_container is required")
    if not port_number and port_label:
        try:
            splitter = int(port_label.split("_P", 1)[0].replace("NP", ""))
            port = int(port_label.split("_P", 1)[1])
            port_number = (splitter - 1) * 8 + port
        except Exception:
            return _json_error("port_number is required when port_label is not NPx_Py")
    if not port_number:
        return _json_error("port_number is required")
    if not port_label:
        port_label = port_number_to_label(port_number)
    try:
        port_status = normalize_status(str(data.get("port_status") or DEFAULT_BULK_STATUS))
    except ValueError as exc:
        return _json_error(str(exc))
    with connect() as con:
        con.execute(
            """
            INSERT INTO nims_ports
                (nap_container, splitter, port_label, port_number, splitter_output_suffix, port_status,
                 account_number, client_name, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(nap_container, port_label) DO UPDATE SET
                splitter = excluded.splitter,
                port_number = excluded.port_number,
                splitter_output_suffix = excluded.splitter_output_suffix,
                port_status = excluded.port_status,
                account_number = excluded.account_number,
                client_name = excluded.client_name,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (
                nap_container,
                splitter_from_label(nap_container, port_label),
                port_label,
                port_number,
                str(data.get("splitter_output_suffix") or "O"),
                port_status,
                data.get("account_number"),
                data.get("client_name"),
            ),
        )
        row = con.execute(
            "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
            (nap_container, port_label),
        ).fetchone()
    return JSONResponse({"ok": True, "port": row_to_dict(row)})


async def bulk_create_ports(request: Request) -> JSONResponse:
    """Create one complete NAP container record set from only the container ID.

    For a container such as ACC001 LP1 NP1-3, this creates 24 records:
    NP1_P1..NP1_P8, NP2_P1..NP2_P8, NP3_P1..NP3_P8.
    Existing records are kept unchanged by default.
    """
    data = await request.json()
    nap_container = normalize_container(data.get("nap_container") or data.get("nap_code"))
    overwrite = bool(data.get("overwrite", False))
    if not nap_container:
        return _json_error("nap_container is required")
    try:
        port_status = normalize_status(str(data.get("port_status") or DEFAULT_BULK_STATUS))
        labels = _bulk_port_labels(nap_container)
    except ValueError as exc:
        return _json_error(str(exc))

    inserted = 0
    updated = 0
    skipped = 0
    with connect() as con:
        for port_number, port_label in labels:
            existing = con.execute(
                "SELECT 1 FROM nims_ports WHERE nap_container = ? AND port_label = ?",
                (nap_container, port_label),
            ).fetchone()
            if existing and not overwrite:
                skipped += 1
                continue
            if existing:
                updated += 1
            else:
                inserted += 1
            con.execute(
                """
                INSERT INTO nims_ports
                    (nap_container, splitter, port_label, port_number, splitter_output_suffix, port_status,
                     account_number, client_name, updated_at)
                VALUES (?, ?, ?, ?, 'O', ?, NULL, NULL, CURRENT_TIMESTAMP)
                ON CONFLICT(nap_container, port_label) DO UPDATE SET
                    splitter = excluded.splitter,
                    port_number = excluded.port_number,
                    splitter_output_suffix = excluded.splitter_output_suffix,
                    port_status = excluded.port_status,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (
                    nap_container,
                    splitter_from_label(nap_container, port_label),
                    port_label,
                    port_number,
                    port_status,
                ),
            )
        rows = [
            row_to_dict(row)
            for row in con.execute(
                "SELECT * FROM nims_ports WHERE nap_container = ? ORDER BY port_number",
                (nap_container,),
            ).fetchall()
        ]
    return JSONResponse(
        {
            "ok": True,
            "nap_container": nap_container,
            "created_count": inserted,
            "updated_count": updated,
            "skipped_existing_count": skipped,
            "total_for_container": len(rows),
            "ports": rows,
        }
    )


async def delete_port(request: Request) -> JSONResponse:
    nap_container = normalize_container(request.path_params["nap_container"])
    port_label = request.path_params["port_label"]
    with connect() as con:
        cur = con.execute(
            "DELETE FROM nims_ports WHERE nap_container = ? AND port_label = ?",
            (nap_container, port_label),
        )
    return JSONResponse({"ok": True, "deleted": cur.rowcount})


def _page() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NIMS Port Admin</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background:#f7f8fb; color:#172033; }
    .card { background:white; border-radius:12px; padding:16px; margin:12px 0; box-shadow:0 1px 6px #0001; }
    input, select, button { padding:8px; margin:4px; border:1px solid #ccd; border-radius:8px; }
    button { background:#0b5fff; color:white; border:none; cursor:pointer; }
    button.secondary { background:#30415d; }
    button.danger { background:#c62828; }
    .hint { color:#5b667a; font-size:0.9rem; margin-top:4px; }
    .notice { color:#30415d; font-size:0.95rem; margin-left:8px; }
    table { width:100%; border-collapse:collapse; background:white; }
    th,td { border-bottom:1px solid #e4e7ef; padding:8px; text-align:left; }
    th { background:#eef2ff; }
  </style>
</head>
<body>
  <h1>NIMS Port Admin</h1>
  <p>Prototype CRUD UI for NAP port records used by the thesis microservices.</p>
  <div class="card">
    <label>Search <input id="filterNap" placeholder="NAP container, splitter, label, account, or client" value="ACC001 LP1 NP1-3"></label>
    <button onclick="loadPorts()">Search</button>
    <button class="secondary" onclick="clearSearch()">Show All</button>
    <span class="notice" id="resultCount"></span>
    <div class="hint">Example searches: ACC001 LP1 NP1-3, REL001, NP2_P4, subscriber name.</div>
  </div>
  <div class="card">
    <h2>Add Full 24-Port NAP Container</h2>
    <input id="bulkNap" placeholder="NAP Container e.g. ACC001 LP1 NP1-3" value="ACC001 LP1 NP1-3">
    <select id="bulkStatus"><option>AVAILABLE</option><option>RESERVED</option><option>ACTIVE</option></select>
    <label><input id="bulkOverwrite" type="checkbox"> overwrite existing records</label>
    <button onclick="createContainerPorts()">Create 24 Records</button>
    <div class="hint">Creates NP1_P1..NP3_P8 from a container ID such as ACC001 LP1 NP1-3 or REL001 LP1 NP1-3. Existing records are skipped unless overwrite is checked.</div>
  </div>
  <div class="card">
    <h2>Add / Update Single Port</h2>
    <input id="nap" placeholder="NAP Container" value="ACC001 LP1 NP1-3">
    <input id="portNumber" placeholder="Port # 1..24" type="number" min="1" max="24">
    <input id="portLabel" placeholder="Port Label e.g. NP1_P1">
    <select id="status"><option>AVAILABLE</option><option>RESERVED</option><option>ACTIVE</option></select>
    <input id="account" placeholder="Subscriber account #">
    <input id="client" placeholder="Client name">
    <button onclick="savePort()">Save</button>
  </div>
  <div class="card"><table><thead><tr><th>NAP Container</th><th>Splitter</th><th>#</th><th>Label</th><th>Status</th><th>Account</th><th>Client</th><th>Action</th></tr></thead><tbody id="rows"></tbody></table></div>
<script>
function escapeHtml(value){
  return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function loadPorts(){
  const search = document.getElementById('filterNap').value;
  const res = await fetch('/ports?search=' + encodeURIComponent(search));
  const data = await res.json();
  if(!data.ok){ alert(data.error || 'Failed to load ports'); return; }
  document.getElementById('resultCount').textContent = `${data.count} record(s)`;
  document.getElementById('rows').innerHTML = data.ports.map(p => `<tr><td>${escapeHtml(p.nap_container)}</td><td>${escapeHtml(p.splitter)}</td><td>${escapeHtml(p.port_number)}</td><td>${escapeHtml(p.port_label)}</td><td>${escapeHtml(p.port_status)}</td><td>${escapeHtml(p.account_number||'')}</td><td>${escapeHtml(p.client_name||'')}</td><td><button onclick='edit(${JSON.stringify(p)})'>Edit</button><button class="danger" onclick="delPort('${encodeURIComponent(p.nap_container)}','${encodeURIComponent(p.port_label)}')">Delete</button></td></tr>`).join('');
}
function clearSearch(){ document.getElementById('filterNap').value=''; loadPorts(); }
function edit(p){ nap.value=p.nap_container; portNumber.value=p.port_number; portLabel.value=p.port_label; status.value=p.port_status; account.value=p.account_number||''; client.value=p.client_name||''; }
async function savePort(){
  const payload = {nap_container:nap.value, port_number:Number(portNumber.value), port_label:portLabel.value, port_status:status.value, account_number:account.value||null, client_name:client.value||null};
  const res = await fetch('/ports', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const data = await res.json(); if(!data.ok) alert(data.error); await loadPorts();
}
async function createContainerPorts(){
  const payload = {nap_container:bulkNap.value, port_status:bulkStatus.value, overwrite:bulkOverwrite.checked};
  const res = await fetch('/ports/bulk-container', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const data = await res.json();
  if(!data.ok){ alert(data.error); return; }
  filterNap.value = data.nap_container;
  alert(`Done. Created ${data.created_count}, updated ${data.updated_count}, skipped ${data.skipped_existing_count}. Total now: ${data.total_for_container}.`);
  await loadPorts();
}
async function delPort(napCode, label){ if(!confirm('Delete '+decodeURIComponent(napCode)+' '+decodeURIComponent(label)+'?')) return; await fetch('/ports/'+napCode+'/'+label, {method:'DELETE'}); await loadPorts(); }
loadPorts();
</script>
</body>
</html>
"""


async def ui(request: Request) -> HTMLResponse:
    return HTMLResponse(_page())


routes = [
    Route("/", ui, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/ports", list_ports, methods=["GET"]),
    Route("/ports", upsert_port, methods=["POST", "PUT"]),
    Route("/ports/bulk-container", bulk_create_ports, methods=["POST"]),
    Route("/ports/{nap_container:path}/{port_label}", get_port, methods=["GET"]),
    Route("/ports/{nap_container:path}/{port_label}", delete_port, methods=["DELETE"]),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
