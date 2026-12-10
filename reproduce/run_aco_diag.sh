#!/bin/bash
# ACO gate diagnosis on dev, one heavy process at a time ($0, filter replies cached).
cd "$(dirname "$0")/.." || exit 1
for ds in musique 2wikimultihopqa; do
  echo "=== $ds" && .venv/bin/python reproduce/aco_diagnosis.py "$ds" dev 2>&1 | grep -v -E "it/s|s/it|INFO" | tail -20
done
