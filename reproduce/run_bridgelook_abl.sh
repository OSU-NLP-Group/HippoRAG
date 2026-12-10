#!/bin/bash
# Ablation of the frozen BridgeLook-2 bridge branch (DeepSeek skeletons, test split, GPU only, report-only). Finished runs are kept in the output file.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
for ds in musique 2wikimultihopqa hotpotqa; do
  echo "=== abl $ds $(date +%H:%M)" >> outputs/bridgelook_abl_test.log
  .venv/bin/python reproduce/bridgelook.py abl --dataset $ds --part test >> outputs/bridgelook_abl_test.log 2>&1
  echo "=== exit $? $(date +%H:%M)" >> outputs/bridgelook_abl_test.log
done
echo done > outputs/bridgelook_abl_done.txt
