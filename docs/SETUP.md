# V2 Thesis PON Port Identifier Setup

Clean working copy created from `/home/lazypandabear/vscode/thesis_pon_port_identifier`.

## What was copied

Copied project files, datasets, images, model weights, audit assets, and database files.

Excluded from the clean copy:

- `.git/` — old repository history excluded intentionally
- `thesis_py313/` — old Windows-style virtual environment excluded intentionally
- `__pycache__/`, `*.pyc`, and Windows `*:Zone.Identifier` metadata files

## Python environment

A fresh Linux virtual environment was created using Python 3.11:

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
source .venv/bin/activate
```

Dependencies are recorded in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Verified smoke-test commands

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
source .venv/bin/activate
python -m compileall -q app tools build_status_dataset_balanced.py run_full_audit.py
python run_full_audit.py --help
python run_full_audit.py \
  --image data/nap_image/from_this_nap.jpg \
  --db test_nims.db \
  --nap_code "ACC001 LP1 NP1" \
  --out audit_v2_smoke.jpg \
  --json audit_v2_smoke.json
```

Expected smoke-test outputs:

- `audit_v2_smoke.jpg`
- `audit_v2_smoke.json`

## Common run command

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
source .venv/bin/activate
python run_full_audit.py \
  --image data/nap_image/from_this_nap.jpg \
  --db test_nims.db \
  --nap_code "ACC001 LP1 NP1" \
  --out audit.jpg \
  --json audit.json
```

## Audit viewer

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
python -m http.server 7000
```

Then open:

```text
http://localhost:7000/audit_viewer.html
```
