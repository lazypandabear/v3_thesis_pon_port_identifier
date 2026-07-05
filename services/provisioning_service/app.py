#!/usr/bin/env python3
"""Provisioning job-order microservice and simple dispatcher UI."""

from __future__ import annotations

import json
import uuid
from typing import Any

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from services.shared.nims_db import connect, get_db_path, next_available_port, normalize_container, row_to_dict, utc_now


def _json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message}, status_code=status_code)


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "service": "provisioning-service", "db_path": str(get_db_path())})


async def list_jobs(request: Request) -> JSONResponse:
    with connect() as con:
        rows = [row_to_dict(row) for row in con.execute("SELECT * FROM provisioning_jobs ORDER BY created_at DESC").fetchall()]
    return JSONResponse({"ok": True, "count": len(rows), "jobs": rows})


async def create_job(request: Request) -> JSONResponse:
    data = await request.json()
    nap_container = normalize_container(data.get("nap_container") or data.get("nap_code"))
    account = str(data.get("subscriber_account_number") or data.get("account_number") or "").strip()
    if not nap_container:
        return _json_error("nap_container is required")
    if not account:
        return _json_error("subscriber_account_number is required")
    job_id = str(data.get("job_id") or f"JO-{uuid.uuid4().hex[:8].upper()}")
    now = utc_now()
    with connect() as con:
        con.execute(
            """
            INSERT INTO provisioning_jobs
                (job_id, nap_container, requested_port_label, subscriber_account_number,
                 subscriber_name, technician_name, job_status, notes, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
            """,
            (
                job_id,
                nap_container,
                data.get("requested_port_label"),
                account,
                data.get("subscriber_name"),
                data.get("technician_name"),
                data.get("notes"),
                now,
                now,
            ),
        )
        row = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
    return JSONResponse({"ok": True, "job": row_to_dict(row)})


async def get_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with connect() as con:
        row = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        return _json_error("Job not found", 404)
    return JSONResponse({"ok": True, "job": row_to_dict(row)})


async def update_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    data = await request.json()
    with connect() as con:
        existing = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if existing is None:
            return _json_error("Job not found", 404)
        current = dict(existing)

        nap_container = normalize_container(data.get("nap_container") or data.get("nap_code") or current.get("nap_container"))
        requested_port_label = data.get("requested_port_label", current.get("requested_port_label"))
        if requested_port_label is not None:
            requested_port_label = str(requested_port_label).strip().upper() or None
        assigned_port_label = data.get("assigned_port_label", current.get("assigned_port_label"))
        if assigned_port_label is not None:
            assigned_port_label = str(assigned_port_label).strip().upper() or None
        account = str(data.get("subscriber_account_number") or data.get("account_number") or current.get("subscriber_account_number") or "").strip()
        subscriber_name = data.get("subscriber_name", current.get("subscriber_name"))
        technician_name = data.get("technician_name", current.get("technician_name"))
        job_status = str(data.get("job_status") or current.get("job_status") or "OPEN").strip()
        notes = data.get("notes", current.get("notes"))

        if not nap_container:
            return _json_error("nap_container is required")
        if not account:
            return _json_error("subscriber_account_number is required")
        if not job_status:
            return _json_error("job_status is required")

        now = utc_now()
        old_assigned = (current.get("assigned_port_label") or "").strip().upper()
        old_status = current.get("job_status")

        con.execute(
            """
            UPDATE provisioning_jobs
            SET nap_container = ?, requested_port_label = ?, assigned_port_label = ?,
                subscriber_account_number = ?, subscriber_name = ?, technician_name = ?,
                job_status = ?, notes = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (
                nap_container,
                requested_port_label,
                assigned_port_label,
                account,
                subscriber_name,
                technician_name,
                job_status,
                notes,
                now,
                job_id,
            ),
        )

        if old_assigned and old_assigned != (assigned_port_label or "") and old_status != "Closed":
            con.execute(
                """
                UPDATE nims_ports
                SET port_status = 'AVAILABLE', account_number = NULL, client_name = NULL, updated_at = ?
                WHERE nap_container = ? AND port_label = ? AND port_status = 'RESERVED'
                """,
                (now, current.get("nap_container"), old_assigned),
            )

        updated = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
    return JSONResponse({"ok": True, "job": row_to_dict(updated)})


async def delete_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with connect() as con:
        row = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return _json_error("Job not found", 404)
        job = dict(row)
        now = utc_now()
        assigned_port_label = (job.get("assigned_port_label") or "").strip().upper()
        if assigned_port_label and job.get("job_status") != "Closed":
            con.execute(
                """
                UPDATE nims_ports
                SET port_status = 'AVAILABLE', account_number = NULL, client_name = NULL, updated_at = ?
                WHERE nap_container = ? AND port_label = ? AND port_status = 'RESERVED'
                """,
                (now, job.get("nap_container"), assigned_port_label),
            )
        con.execute("DELETE FROM provisioning_jobs WHERE job_id = ?", (job_id,))
    return JSONResponse({"ok": True, "deleted_job_id": job_id, "released_port_label": assigned_port_label or None})


async def recommend_port(request: Request) -> JSONResponse:
    params = request.query_params
    nap_container = normalize_container(params.get("nap_container") or params.get("nap_code"))
    requested_label = (params.get("requested_port_label") or "").strip().upper()
    if not nap_container:
        return _json_error("nap_container is required")
    with connect() as con:
        requested = None
        if requested_label:
            requested = con.execute(
                "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
                (nap_container, requested_label),
            ).fetchone()
            if requested and requested["port_status"] == "AVAILABLE":
                return JSONResponse({"ok": True, "recommended_port": row_to_dict(requested), "reason": "requested_port_available"})
        after_number = int(requested["port_number"]) if requested else 0
        fallback = next_available_port(con, nap_container, after_number)
    return JSONResponse({"ok": fallback is not None, "recommended_port": fallback, "reason": "next_available_port" if fallback else "no_available_port"})


async def complete_job(request: Request) -> JSONResponse:
    """Close a validated provisioning job and update the NIMS port to ACTIVE."""
    job_id = request.path_params["job_id"]
    data: dict = {}
    try:
        data = await request.json()
    except Exception:
        pass
    with connect() as con:
        job = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if job is None:
            return _json_error(f"Job not found: {job_id}", 404)
        job = dict(job)
        port_label = str(data.get("assigned_port_label") or job.get("assigned_port_label") or "").strip().upper()
        nap_container = str(data.get("nap_container") or job.get("nap_container") or "").strip()
        technician = str(data.get("technician_name") or job.get("technician_name") or "").strip()
        now = utc_now()
        con.execute(
            "UPDATE provisioning_jobs SET job_status = 'Closed', technician_name = COALESCE(?, technician_name), updated_at = ? WHERE job_id = ?",
            (technician or None, now, job_id),
        )
        if port_label and nap_container:
            con.execute(
                """
                UPDATE nims_ports
                SET port_status = 'ACTIVE',
                    account_number = COALESCE(account_number, ?),
                    client_name = COALESCE(client_name, ?),
                    updated_at = ?
                WHERE nap_container = ? AND port_label = ?
                """,
                (
                    job.get("subscriber_account_number"),
                    job.get("subscriber_name"),
                    now,
                    nap_container,
                    port_label,
                ),
            )
        updated_job = dict(con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone())
        updated_port = None
        if port_label and nap_container:
            row = con.execute(
                "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
                (nap_container, port_label),
            ).fetchone()
            updated_port = dict(row) if row else None
    return JSONResponse({
        "ok": True,
        "job_id": job_id,
        "job_status": "Closed",
        "nims_port_status": updated_port.get("port_status") if updated_port else None,
        "port_label": port_label or None,
        "message": f"Job {job_id} status set to 'Closed'. NIMS port {port_label} updated to 'ACTIVE'.",
        "job": updated_job,
        "nims_port": updated_port,
    })


async def assign_port(request: Request) -> JSONResponse:
    data = await request.json()
    job_id = str(data.get("job_id") or "").strip()
    nap_container = normalize_container(data.get("nap_container") or data.get("nap_code"))
    requested_label = str(data.get("requested_port_label") or "").strip().upper()
    site_available = bool(data.get("site_available", True))
    account = str(data.get("subscriber_account_number") or data.get("account_number") or "").strip()
    client_name = data.get("subscriber_name") or data.get("client_name")

    with connect() as con:
        job = None
        if job_id:
            job = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job is None:
                return _json_error("Job not found", 404)
            nap_container = nap_container or job["nap_container"]
            requested_label = requested_label or (job["requested_port_label"] or "")
            account = account or job["subscriber_account_number"]
            client_name = client_name or job["subscriber_name"]
        if not nap_container:
            return _json_error("nap_container is required")
        if not account:
            return _json_error("subscriber_account_number is required")

        requested = None
        if requested_label:
            requested = con.execute(
                "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
                (nap_container, requested_label),
            ).fetchone()
        if site_available and requested is not None and requested["port_status"] == "AVAILABLE":
            assigned = dict(requested)
            reason = "requested_port_available"
        else:
            after_number = int(requested["port_number"]) if requested else 0
            assigned = next_available_port(con, nap_container, after_number)
            reason = "site_unavailable_next_available" if requested else "first_available_port"
        if assigned is None:
            return _json_error("No AVAILABLE port found for this NAP", 409)

        con.execute(
            """
            UPDATE nims_ports
            SET port_status = 'RESERVED', account_number = ?, client_name = ?, updated_at = CURRENT_TIMESTAMP
            WHERE nap_container = ? AND port_label = ?
            """,
            (account, client_name, nap_container, assigned["port_label"]),
        )
        if job_id:
            con.execute(
                """
                UPDATE provisioning_jobs
                SET assigned_port_label = ?, job_status = 'ASSIGNED', updated_at = ?
                WHERE job_id = ?
                """,
                (assigned["port_label"], utc_now(), job_id),
            )
        updated = con.execute(
            "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
            (nap_container, assigned["port_label"]),
        ).fetchone()
    return JSONResponse({"ok": True, "assigned_port": row_to_dict(updated), "reason": reason, "job_id": job_id or None})


def _page() -> str:
    return """
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Provisioning Job Orders</title>
<style>
body{font-family:Arial,sans-serif;margin:24px;background:#f7f8fb;color:#172033}.card{background:white;border-radius:12px;padding:16px;margin:12px 0;box-shadow:0 1px 6px #0001}input,select,textarea,button{padding:8px;margin:4px;border:1px solid #ccd;border-radius:8px}textarea{vertical-align:top}button{background:#0b5fff;color:white;border:none;cursor:pointer}.secondary{background:#586476}.danger{background:#c62828}.muted{color:#667085;font-size:12px}table{width:100%;border-collapse:collapse;background:white}th,td{border-bottom:1px solid #e4e7ef;padding:8px;text-align:left}th{background:#eef2ff}.actions{white-space:nowrap}.edit-mode{outline:3px solid #f2c94c}
</style>
</head><body><h1>Provisioning Job Orders</h1><p>Create work orders for technicians and assign requested/next available ports.</p>
<div class="card" id="jobFormCard"><h2 id="formTitle">New Job Order</h2><input id="editJobId" type="hidden"><input id="nap" value="ACC001 LP1 NP1-3" placeholder="NAP Container"><input id="requested" placeholder="Requested port e.g. NP1_P6"><input id="acct" placeholder="Subscriber account #"><input id="sub" placeholder="Subscriber name"><input id="tech" placeholder="Technician"><input id="status" value="OPEN" placeholder="Status e.g. OPEN, ASSIGNED, Drop Cable Installed"><input id="assigned" placeholder="Assigned port e.g. NP1_P7"><textarea id="notes" placeholder="Notes" rows="1"></textarea><button id="saveButton" onclick="saveJob()">Create Job</button><button class="secondary" onclick="resetForm()">Clear</button><div class="muted">Tip: Click Edit in the table to load a JO here. Delete releases a RESERVED assigned port unless the JO is already Closed.</div></div>
<div class="card"><h2>Assign Port</h2><input id="job" placeholder="Job ID"><label><input id="siteok" type="checkbox" checked> Requested port available at site</label><button onclick="assignJob()">Assign / Recommend</button><pre id="result"></pre></div>
<div class="card"><button onclick="loadJobs()">Refresh Jobs</button><table><thead><tr><th>Job</th><th>NAP Container</th><th>Requested</th><th>Assigned</th><th>Account</th><th>Subscriber</th><th>Tech</th><th>Status</th><th>Actions</th></tr></thead><tbody id="rows"></tbody></table></div>
<script>
let cachedJobs=[];
function esc(v){return String(v??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
async function api(path, options={}){ const r=await fetch(path,options); const d=await r.json(); if(!d.ok){ throw new Error(d.error||`Request failed: ${r.status}`); } return d; }
async function loadJobs(){ const d=await api('/jobs'); cachedJobs=d.jobs; rows.innerHTML=d.jobs.map(j=>`<tr><td>${esc(j.job_id)}</td><td>${esc(j.nap_container)}</td><td>${esc(j.requested_port_label)}</td><td>${esc(j.assigned_port_label)}</td><td>${esc(j.subscriber_account_number)}</td><td>${esc(j.subscriber_name)}</td><td>${esc(j.technician_name)}</td><td>${esc(j.job_status)}</td><td class="actions"><button class="secondary" onclick="editJob('${esc(j.job_id)}')">Edit</button><button class="danger" onclick="deleteJob('${esc(j.job_id)}')">Delete</button></td></tr>`).join(''); }
function resetForm(){ editJobId.value=''; formTitle.textContent='New Job Order'; saveButton.textContent='Create Job'; jobFormCard.classList.remove('edit-mode'); nap.value='ACC001 LP1 NP1-3'; requested.value=''; acct.value=''; sub.value=''; tech.value=''; status.value='OPEN'; assigned.value=''; notes.value=''; }
function editJob(jobId){ const j=cachedJobs.find(x=>x.job_id===jobId); if(!j){ alert('Job not found in current table. Refresh and try again.'); return; } editJobId.value=j.job_id; formTitle.textContent=`Edit Job Order ${j.job_id}`; saveButton.textContent='Save Changes'; jobFormCard.classList.add('edit-mode'); job.value=j.job_id; nap.value=j.nap_container||''; requested.value=j.requested_port_label||''; acct.value=j.subscriber_account_number||''; sub.value=j.subscriber_name||''; tech.value=j.technician_name||''; status.value=j.job_status||'OPEN'; assigned.value=j.assigned_port_label||''; notes.value=j.notes||''; window.scrollTo({top:0,behavior:'smooth'}); }
async function saveJob(){ const payload={nap_container:nap.value, requested_port_label:requested.value||null, assigned_port_label:assigned.value||null, subscriber_account_number:acct.value, subscriber_name:sub.value||null, technician_name:tech.value||null, job_status:status.value, notes:notes.value||null}; try{ let d; if(editJobId.value){ d=await api(`/jobs/${encodeURIComponent(editJobId.value)}`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}); } else { d=await api('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}); } job.value=d.job.job_id; resetForm(); await loadJobs(); }catch(e){ alert(e.message); } }
async function deleteJob(jobId){ if(!confirm(`Delete Job Order ${jobId}? This cannot be undone.`)) return; try{ const d=await api(`/jobs/${encodeURIComponent(jobId)}`,{method:'DELETE'}); result.textContent=JSON.stringify(d,null,2); if(job.value===jobId) job.value=''; if(editJobId.value===jobId) resetForm(); await loadJobs(); }catch(e){ alert(e.message); } }
async function assignJob(){ try{ const d=await api('/assign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({job_id:job.value, site_available:siteok.checked})}); result.textContent=JSON.stringify(d,null,2); await loadJobs(); }catch(e){ alert(e.message); } }
loadJobs();
</script></body></html>
"""

async def ui(request: Request) -> HTMLResponse:
    return HTMLResponse(_page())


routes = [
    Route("/", ui, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/jobs", list_jobs, methods=["GET"]),
    Route("/jobs", create_job, methods=["POST"]),
    Route("/jobs/{job_id}", get_job, methods=["GET"]),
    Route("/jobs/{job_id}", update_job, methods=["PUT"]),
    Route("/jobs/{job_id}", delete_job, methods=["DELETE"]),
    Route("/jobs/{job_id}/complete", complete_job, methods=["POST"]),
    Route("/recommend", recommend_port, methods=["GET"]),
    Route("/assign", assign_port, methods=["POST"]),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

