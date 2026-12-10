#!/bin/bash
# M2 sweep on dev with the Luna filter cache ($0): top unfiltered facts instead of the dense fallback when the filter keeps none.
# Waits for the DeepSeek dev run: one heavy process at a time.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f run_deepseek_dev.sh > /dev/null; do sleep 60; done
export HF_HUB_OFFLINE=1
L=(--qa_llm_name gpt-6-luna --part dev --base none --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2)
for ds in musique 2wikimultihopqa hotpotqa; do
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${L[@]}" --name m2 --grid empty_filter_facts=0,1,3,5 > outputs/m2_${ds}.log 2>&1
done
touch outputs/m2_done.txt
