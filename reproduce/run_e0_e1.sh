#!/bin/bash
# E0 (oracle + edge counts) then E1 (CE scale variants), dev only, one heavy process at a time, $0 (filter cached).
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
for ds in musique 2wikimultihopqa; do
  .venv/bin/python reproduce/e0_oracle.py $ds dev > outputs/e0_oracle_${ds}.log 2>&1
done
L=(--qa_llm_name gpt-6-luna --part dev --base none --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0)
for ds in musique 2wikimultihopqa; do
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${L[@]}" --name e1_scale --grid rerank_link_weight=1,2,3 --grid 'rerank_link_scale="","fill","max"' > outputs/e1_scale_${ds}.log 2>&1
done
