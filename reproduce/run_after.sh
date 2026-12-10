#!/bin/bash
# Runs after run_overnight.sh, one process at a time: (1) HotpotQA dev gate = link-aware CE config vs the stored dev baseline, retrieval only,
# filter served from the cache the baseline run filled (no paid calls); (2) 2Wiki random-fact control (its test filter replies are cached by now).
cd "$(dirname "$0")/.." || exit 1
until [ -f outputs/overnight_done.txt ]; do sleep 60; done
G=(--grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0,2 --grid rerank_link_weight=0,2)
.venv/bin/python reproduce/sweep_retrieval.py --dataset hotpotqa --qa_llm_name gpt-6-luna --part dev --base outputs/hotpotqa/per_question_hipporag_gpt-6-luna_dev.jsonl --name gate "${G[@]}" > outputs/hotpotqa_gate_dev.log 2>&1
touch outputs/hotpotqa_gate_done.txt
.venv/bin/python reproduce/sweep_retrieval.py --dataset 2wikimultihopqa --qa_llm_name gpt-6-luna --part test --base none --name control \
  --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","random"' \
  > outputs/2wikimultihopqa/control_2wiki_test.log 2>&1
