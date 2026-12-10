#!/bin/bash
# BridgeLook $0 checks on MuSiQue dev with early stop: C2 -> C3 -> C4 (branch A lists from `bridgelook.py c4a` must exist).
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
L=outputs/bridgelook_dev.log
for s in c2 c3 c4; do
  echo "=== $s $(date +%H:%M)" >> $L
  .venv/bin/python reproduce/bridgelook.py $s >> $L 2>&1; code=$?
  echo "=== exit $code" >> $L
  [ $code = 0 ] || { echo "stopped at: $s" > outputs/bridgelook_done.txt; exit $code; }
done
echo "all passed" > outputs/bridgelook_done.txt
