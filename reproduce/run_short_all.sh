#!/bin/bash
# Link-aware (triple-augmented) CE + the shared short-answer prompt on 2Wiki and HotpotQA test (MuSiQue is done by run_short.sh). One process at a time.
cd "$(dirname "$0")/.." || exit 1
L=(--qa_llm_name gpt-6-luna --rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2 --qa_prompt short --part test --tag _link_short_test)
.venv/bin/python main.py --dataset 2wikimultihopqa "${L[@]}" > outputs/2wikimultihopqa/qa_link_short_test.log 2>&1 || exit 1
.venv/bin/python main.py --dataset hotpotqa "${L[@]}" > outputs/hotpotqa_link_short_test.log 2>&1 || exit 1
touch outputs/short_all_done.txt
