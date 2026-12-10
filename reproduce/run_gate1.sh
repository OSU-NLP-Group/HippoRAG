#!/bin/bash
# Gate 1; thresholds are fixed before the run.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/bridgelook_extra.py p0y > outputs/bridgelook_gate1.log 2>&1
echo "exit $?" > outputs/bridgelook_gate1_done.txt
