#!/bin/bash
# Frozen BridgeLook-2 test config with GLM-5.3-Flash as the online LLM (filter+skeleton, reader). A step is skipped when its output exists.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1 BL_LLM=zai-org/glm-5.3-flash BL_TAG=_glm
for ds in musique 2wikimultihopqa hotpotqa; do
  L=outputs/bridgelook_glm_test_$ds.log
  for step in d1a d1b read; do
    case $step in d1a) out=outputs/$ds/bridgelook_d1_test_glm.json;; d1b) out=outputs/$ds/bridgelook_top5_test_glm.json;; read) out=outputs/$ds/bridgelook_read_test_glm.json;; esac
    [ -f $out ] && continue
    echo "=== $step $(date +%H:%M)" >> $L
    .venv/bin/python reproduce/bridgelook.py $step --dataset $ds --part test >> $L 2>&1
    echo "=== exit $?" >> $L
  done
done
echo done > outputs/bridgelook_glm_test_done.txt
