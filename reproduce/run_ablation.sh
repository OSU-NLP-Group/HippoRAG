#!/bin/bash
# Ablations of the link-aware CE on test, retrieval only, filter from cache (no paid calls):
# query = same filtered facts for every candidate (per-query, not per-passage); boost = linked candidates first, no cross-encoder.
cd "$(dirname "$0")/.." || exit 1
G=(--grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","query","boost"')
for spec in "musique outputs/musique/per_question_hipporag_gpt-6-luna.jsonl --adopt_legacy_openie true" \
            "2wikimultihopqa outputs/2wikimultihopqa/per_question_hipporag_gpt-6-luna_test.jsonl" \
            "hotpotqa outputs/hotpotqa/per_question_hipporag_gpt-6-luna_test.jsonl"; do
  set -- $spec; ds=$1; base=$2; shift 2
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds --qa_llm_name gpt-6-luna --part test --base $base "$@" --name ablation "${G[@]}" > outputs/ablation_$ds.log 2>&1
done
touch outputs/ablation_done.txt
