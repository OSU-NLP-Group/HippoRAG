#!/bin/bash
# SkelBind dev pipeline with early stop: P0 -> P3 -> P2 (100 deep questions, then all 300) -> E1 MuSiQue -> 2Wiki -> HotpotQA.
# Each step exits 0 (go) or 3 (stop, gate failed); the first non-zero exit ends the run. P2/E1 call DeepSeek (paid, approved).
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
L=outputs/skelbind_dev.log
step() { echo "=== $* $(date +%H:%M)" >> $L; .venv/bin/python reproduce/skelbind.py "$@" >> $L 2>&1; code=$?; echo "=== exit $code" >> $L; [ $code = 0 ] || { echo "stopped at: $*" > outputs/skelbind_done.txt; exit $code; }; }
step p0
step p3
step p2 --limit 100
step p2
for ds in musique 2wikimultihopqa hotpotqa; do step e1 --dataset $ds; done
echo "all steps passed" > outputs/skelbind_done.txt
