#!/bin/bash
# Link-aware CE + the short-answer prompt on MuSiQue test (the prompt exists only for MuSiQue). Compare with per_question_..._link_test.jsonl.
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python main.py --dataset musique --adopt_legacy_openie true --qa_llm_name gpt-6-luna --rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2 --qa_prompt short --part test --tag _link_short_test > outputs/musique/qa_link_short_test.log 2>&1
touch outputs/short_done.txt
