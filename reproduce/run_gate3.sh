#!/bin/bash
# Gate 3; thresholds are fixed before the run.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/bridgelook_extra.py p0w > outputs/bridgelook_gate3.log 2>&1
echo "exit $?" > outputs/bridgelook_gate3_done.txt
