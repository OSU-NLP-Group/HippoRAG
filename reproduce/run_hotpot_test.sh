#!/bin/bash
# HotpotQA test after the dev gate passed (R@5 +5.3, p<0.001), plus the missing 2Wiki test baseline. One process at a time, stops at the first failure.
cd "$(dirname "$0")/.." || exit 1
L=(--qa_llm_name gpt-6-luna --rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2)
.venv/bin/python main.py --dataset hotpotqa --qa_llm_name gpt-6-luna --part test --tag _test > outputs/hotpotqa_baseline_test.log 2>&1 || exit 1
.venv/bin/python main.py --dataset hotpotqa "${L[@]}" --part test --tag _link_test > outputs/hotpotqa_link_test.log 2>&1 || exit 1
.venv/bin/python main.py --dataset 2wikimultihopqa --qa_llm_name gpt-6-luna --part test --tag _test > outputs/2wikimultihopqa/qa_base_test.log 2>&1 || exit 1
S=(--dataset hotpotqa --qa_llm_name gpt-6-luna --part test --base outputs/hotpotqa/per_question_hipporag_gpt-6-luna_test.jsonl)
.venv/bin/python reproduce/sweep_retrieval.py "${S[@]}" --name gate_test --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0,2 --grid rerank_link_weight=0,2 > outputs/hotpotqa_gate_test.log 2>&1
.venv/bin/python reproduce/sweep_retrieval.py "${S[@]}" --name control_test --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","random"' > outputs/hotpotqa_control_test.log 2>&1
touch outputs/hotpot_test_done.txt
