#!/bin/bash
# Gate 2; thresholds are fixed before the run.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/bridgelook_extra.py p0z > outputs/bridgelook_gate2.log 2>&1
echo "exit $?" > outputs/bridgelook_gate2_done.txt
