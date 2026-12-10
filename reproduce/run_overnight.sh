#!/bin/bash
# Overnight chain, one heavy process at a time, stops at the first failure:
# 1) EM/F1 of "chi lien ket" on MuSiQue test and 2Wiki test; 2) HotpotQA index (OpenIE + embeddings) and baseline run on the 300 dev questions.
# The HotpotQA dev gate and the test run are decided by hand afterwards.
cd "$(dirname "$0")/.." || exit 1
until [ -f outputs/control_done.txt ]; do sleep 30; done
L=(--qa_llm_name gpt-6-luna --rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2 --part test --tag _link_test)
.venv/bin/python main.py --dataset musique --adopt_legacy_openie true "${L[@]}" > outputs/musique/qa_link_test.log 2>&1 || exit 1
.venv/bin/python main.py --dataset 2wikimultihopqa "${L[@]}" > outputs/2wikimultihopqa/qa_link_test.log 2>&1 || exit 1
.venv/bin/python main.py --dataset hotpotqa --index_only true > outputs/hotpotqa_index.log 2>&1 || exit 1
.venv/bin/python main.py --dataset hotpotqa --qa_llm_name gpt-6-luna --part dev --tag _dev > outputs/hotpotqa_baseline.log 2>&1 || exit 1
touch outputs/overnight_done.txt
