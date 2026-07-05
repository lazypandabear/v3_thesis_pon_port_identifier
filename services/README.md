# PON/NAP Thesis Microservices

This folder contains lightweight local prototype services for the thesis NAP audit, NIMS, and provisioning workflow. The services are intentionally separated so each concern can be run, tested, and replaced independently.

## Recommended local stack

Run these from the repository root:

`/home/lazypandabear/vscode/v2_thesis_pon_port_identifier`

Recommended ports used by the mobile app:

- Geometry-aware audit API: `8008`
- Provisioning job-order API: `8010`
- Optional NIMS CRUD/admin UI: `8011`

The Flutter mobile app currently defaults to:

```text
Geometry API URL:      http://172.31.113.176:8008
Provisioning API URL:  http://172.31.113.176:8010
```

If the laptop LAN IP changes, update the URLs on the mobile app start screen.

## Folder layout

- `shared/`
  - Shared SQLite/NIMS helper code.
  - `nims_db.py` manages schema creation, DB path resolution, status normalization, port-label conversion, and next-available-port lookup.
- `nims_service/`
  - NIMS CRUD API plus simple browser UI for port records.
- `provisioning_service/`
  - Provisioning job-order API plus simple dispatcher UI.
- `../mobile_audit_api.py`
  - Geometry-aware audit API used by the mobile app for image upload, NAP/port audit, overlay generation, NIMS comparison, and phone calibration manifest handling.

## Database

Default DB path:

```bash
/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/test_nims.db
```

Override with:

```bash
export NIMS_DB_PATH=/path/to/test_nims.db
```

The shared helper auto-creates required tables:

- `nims_ports`
- `provisioning_jobs`

For repeatable demo data:

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python tools/init_nims_db.py
```

## Install dependencies

The verified Python environment for this project is:

```bash
/tmp/pon_roi_venv/bin/python
```

Install/update dependencies if needed:

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python -m pip install -r requirements.txt
```

Service packages include Starlette and Uvicorn. The geometry audit API also depends on the thesis CV/ROI pipeline dependencies available in the same environment.

## Run services

### One-command launcher

Run all three backend services together from the repository root:

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
./scripts/run_all_backend_services.sh
```

The launcher starts:

- Geometry-aware audit API on `8008`.
- Provisioning job-order API on `8010`.
- NIMS CRUD/admin UI on `8011`.

It writes logs to `.backend-logs/`, uses the existing demo SQLite DB at `test_nims.db` by default, waits for each `/health` endpoint, and stops all services when you press `Ctrl+C`.

Override host, ports, Python, or DB path if needed:

```bash
HOST=127.0.0.1 \
AUDIT_PORT=8008 \
PROVISIONING_PORT=8010 \
NIMS_PORT=8011 \
PYTHON=/tmp/pon_roi_venv/bin/python \
NIMS_DB_PATH=/path/to/nims.sqlite \
./scripts/run_all_backend_services.sh
```

### Manual run commands

Open each service in a separate terminal.

### Terminal 1 — geometry-aware mobile audit API

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python -m uvicorn mobile_audit_api:app --host 0.0.0.0 --port 8008
```

Health check:

```bash
curl http://127.0.0.1:8008/health
```

Expected shape:

```json
{
  "ok": true,
  "service": "geometry-aware-nap-audit-api",
  "db_exists": true,
  "output_root": "..."
}
```

Mobile app use:

```text
Geometry API URL = http://<laptop-lan-ip>:8008
```

Main endpoint:

```text
POST /audit
```

The mobile app sends multipart image files plus NAP code and optional phone calibration manifest. The API returns audit summaries, port predictions, NIMS comparison fields, overlay image data, and calibration status.

### Terminal 2 — provisioning job-order API

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python -m uvicorn services.provisioning_service.app:app --host 0.0.0.0 --port 8010
```

Health checks:

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/jobs
```

Expected shape:

```json
{"ok": true, "service": "provisioning-service", "db_path": ".../test_nims.db"}
{"ok": true, "count": 0, "jobs": []}
```

Open dispatcher UI:

```text
http://127.0.0.1:8010/
```

Mobile app use:

```text
Provisioning API URL = http://<laptop-lan-ip>:8010
```

Key endpoints:

- `GET /health` — service check.
- `GET /jobs` — list job orders.
- `POST /jobs` — create job order.
- `GET /jobs/{job_id}` — get one job.
- `GET /recommend?nap_code=<NAP>&requested_port_label=<LABEL>` — recommend requested or next available port.
- `POST /assign` — assign requested/next available port and update NIMS.

Example create job:

```bash
curl -X POST http://127.0.0.1:8010/jobs \
  -H 'Content-Type: application/json' \
  -d '{
    "nap_code": "ACC001 LP1 NP1",
    "requested_port_label": "NP1_P6",
    "subscriber_account_number": "TEST-0001",
    "subscriber_name": "Test Subscriber",
    "technician_name": "Field Tech"
  }'
```

Example recommend:

```bash
curl 'http://127.0.0.1:8010/recommend?nap_code=ACC001%20LP1%20NP1&requested_port_label=NP1_P6'
```

Example assign:

```bash
curl -X POST http://127.0.0.1:8010/assign \
  -H 'Content-Type: application/json' \
  -d '{
    "job_id": "JO-REPLACE-ME",
    "nap_code": "ACC001 LP1 NP1",
    "requested_port_label": "NP1_P6",
    "site_available": true,
    "subscriber_account_number": "TEST-0001",
    "subscriber_name": "Test Subscriber"
  }'
```

Assignment behavior:

1. If the requested port exists and is `AVAILABLE`, it assigns that port.
2. Otherwise, it assigns the next available port after the requested port.
3. It updates `nims_ports.port_status` to `ACTIVE`.
4. It stores the subscriber account/name in the NIMS port row.
5. If `job_id` exists, it updates the job status to `ASSIGNED`.

### Optional Terminal 3 — NIMS CRUD/admin UI

The provisioning service already updates NIMS through the shared SQLite database. Run this separate NIMS admin UI only if you want to view/edit port records directly in a browser.

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python -m uvicorn services.nims_service.app:app --host 0.0.0.0 --port 8011
```

Open admin UI:

```text
http://127.0.0.1:8011/
```

Health/API checks:

```bash
curl http://127.0.0.1:8011/health
curl 'http://127.0.0.1:8011/ports?nap_code=ACC001%20LP1%20NP1'
```

Key endpoints:

- `GET /health`.
- `GET /ports`.
- `GET /ports?nap_code=<NAP>`.
- `POST /ports` or `PUT /ports` — add/update port.
- `GET /ports/{nap_code}/{port_label}`.
- `DELETE /ports/{nap_code}/{port_label}`.

Example upsert port:

```bash
curl -X POST http://127.0.0.1:8011/ports \
  -H 'Content-Type: application/json' \
  -d '{
    "nap_code": "ACC001 LP1 NP1",
    "port_number": 6,
    "port_label": "NP1_P6",
    "port_status": "AVAILABLE",
    "account_number": null,
    "client_name": null
  }'
```

## Full mobile workflow

1. Start the geometry API on port `8008`.
2. Start the provisioning API on port `8010`.
3. Optional: start the NIMS admin UI on port `8011`.
4. Confirm services with `/health`.
5. Run/install the Flutter app from `/home/lazypandabear/vscode/nap_audit_mobile`.
6. In the app, set:
   - Geometry API URL: `http://<laptop-lan-ip>:8008`
   - Provisioning API URL: `http://<laptop-lan-ip>:8010`
7. Enter the NAP code exactly as stored in NIMS.
8. Capture/upload NAP images.
9. Review AI-vs-NIMS port status output.
10. If a provisioning job is present, assign the recommended port from the report page.
11. Save/share JSON, CSV, and PDF exports from the app.

## Developer verification checklist

### Backend import/smoke check

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python - <<'PY'
import importlib
for name in [
    'mobile_audit_api',
    'services.provisioning_service.app',
    'services.nims_service.app',
]:
    m = importlib.import_module(name)
    print(name, 'import_ok', hasattr(m, 'app'))
PY
```

### Provisioning API smoke check

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
/tmp/pon_roi_venv/bin/python -m uvicorn services.provisioning_service.app:app --host 127.0.0.1 --port 8010
```

In another terminal:

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/jobs
```

### Mobile verification

```bash
cd /home/lazypandabear/vscode/nap_audit_mobile
dart format lib/main.dart test/session_model_test.dart test/widget_test.dart
flutter test
flutter analyze
flutter build apk --debug
```

Expected current result:

- All tests pass.
- No analyzer issues.
- APK appears at `build/app/outputs/flutter-apk/app-debug.apk`.

## Troubleshooting

### Phone cannot connect to services

- Run Uvicorn with `--host 0.0.0.0`.
- Use the laptop's LAN IP in the mobile app, not `127.0.0.1`.
- Make sure phone and laptop are on the same Wi-Fi/network.
- Open firewall rules for ports `8008` and `8010`.
- If WSL2 blocks inbound traffic, forward the Windows LAN port to the WSL service with Windows `netsh interface portproxy`.

### Wrong NAP code gives no useful comparison

The NAP container entered in the mobile app must match `nims_ports.nap_container` in the SQLite DB. API calls still accept legacy `nap_code` as an alias for compatibility. Example demo value used by the local UI:

```text
ACC001 LP1 NP1
```

### Requested port is not assigned

The provisioning service assigns the requested port only when:

- The requested port exists in `nims_ports` for the same `nap_code`.
- Its `port_status` is `AVAILABLE`.
- The mobile app/backend request says the site port is available.

Otherwise, it recommends/assigns the next available port.

### Production limitation

These services are local thesis prototypes. Production integration should replace direct SQLite writes with the approved NIMS API, authentication, authorization, audit logging, and data privacy controls.
