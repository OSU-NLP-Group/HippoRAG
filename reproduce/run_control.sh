#!/bin/bash
# Random-fact control for the link-aware CE: retrieval only, filter served from cache (no paid calls). One process at a time.
cd "$(dirname "$0")/.." || exit 1
G=(--grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","random"')
.venv/bin/python reproduce/sweep_retrieval.py --dataset musique --qa_llm_name gpt-6-luna --adopt_legacy_openie true --part test --name control "${G[@]}" > outputs/musique/overnight/control_musique_test.log 2>&1
.venv/bin/python reproduce/sweep_retrieval.py --dataset 2wikimultihopqa --qa_llm_name gpt-6-luna --part test --base outputs/2wikimultihopqa/per_question_hipporag_gpt-6-luna.jsonl --name control "${G[@]}" > outputs/2wikimultihopqa/control_2wiki_test.log 2>&1
touch outputs/control_done.txt
