#!/bin/bash
# Resume the frozen test run after an interrupted session: a step is skipped when its output exists; LLM replies are cached.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
for ds in musique 2wikimultihopqa hotpotqa; do
  L=outputs/bridgelook_test_$ds.log
  for step in d1a d1b read; do
    case $step in d1a) out=outputs/$ds/bridgelook_d1_test.json;; d1b) out=outputs/$ds/bridgelook_top5_test.json;; read) out=outputs/$ds/bridgelook_read_test.json;; esac
    [ -f $out ] && continue
    echo "=== $step (resume) $(date +%H:%M)" >> $L
    .venv/bin/python reproduce/bridgelook.py $step --dataset $ds --part test >> $L 2>&1
    echo "=== exit $?" >> $L
  done
done
echo done > outputs/bridgelook_test_done.txt
