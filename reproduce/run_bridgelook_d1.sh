#!/bin/bash
# D1 on 2Wiki then HotpotQA dev (DeepSeek merged filter+skeleton call, bridge branch without gate); stop at the first failed gate.
# d1a is skipped when its output exists (its DeepSeek calls are already paid).
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
for ds in 2wikimultihopqa hotpotqa; do
  L=outputs/bridgelook_d1_$ds.log
  if [ ! -f outputs/$ds/bridgelook_d1_dev.json ]; then
    .venv/bin/python reproduce/bridgelook.py d1a --dataset $ds > $L 2>&1 || { echo "d1a failed on $ds" > outputs/bridgelook_d1_done.txt; exit 1; }
  fi
  .venv/bin/python reproduce/bridgelook.py d1b --dataset $ds >> $L 2>&1; code=$?
  [ $code = 0 ] || { echo "stopped at: $ds (exit $code)" > outputs/bridgelook_d1_done.txt; exit $code; }
done
echo "all passed" > outputs/bridgelook_d1_done.txt
