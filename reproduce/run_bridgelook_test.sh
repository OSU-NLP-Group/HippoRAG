#!/bin/bash
# Frozen BridgeLook-2 (no gate) on TEST, run once: restore the MuSiQue dev d1b files (smoke test overwrote them, $0), wait until the
# Deploy gateway answers again, then per dataset: d1a (merged filter+skeleton calls, paid), d1b (R@5), read (EM/F1, paid).
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/bridgelook.py d1b --dataset musique > outputs/bridgelook_d1b_musique_dev_restore.log 2>&1
healthy() { .venv/bin/python -c "
import os, sys
from openai import OpenAI
r = OpenAI(api_key=os.environ['DEPLOY_API_KEY'], base_url='https://api-sf1.deploy.com/api/v1').chat.completions.create(
    model='deepseek-ai/deepseek-v4.1-flash-1017', messages=[{'role': 'user', 'content': 'Say OK.'}], max_completion_tokens=300)
sys.exit(0 if r.choices else 1)" 2>/dev/null; }
for k in $(seq 1 72); do healthy && break; echo "gateway down $(date +%H:%M)" >> outputs/bridgelook_test_wait.log; sleep 600; done
healthy || { echo "gateway still down after 12 h" > outputs/bridgelook_test_done.txt; exit 1; }
for ds in musique 2wikimultihopqa hotpotqa; do
  L=outputs/bridgelook_test_$ds.log
  for step in d1a d1b read; do
    echo "=== $step $(date +%H:%M)" >> $L
    .venv/bin/python reproduce/bridgelook.py $step --dataset $ds --part test >> $L 2>&1
    echo "=== exit $?" >> $L
  done
done
echo done > outputs/bridgelook_test_done.txt
