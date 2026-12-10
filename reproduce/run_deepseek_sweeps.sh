#!/bin/bash
# DeepSeek R@5 sweeps for the datasets whose filter cache had misses (empty replies are not cached): --allow_llm re-asks only those questions (a few cents).
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
M=deepseek-ai/deepseek-v4.1-flash-1017
D=(--allow_llm --qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part test)
S=(--grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20)
for ds in musique hotpotqa; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  base=$(ls outputs/$ds/per_question_*deepseek*_deepseek_base_test.jsonl | head -1)
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --base "$base" --name deepseek_gate "${S[@]}" --grid rerank_weight=0,2 --grid rerank_link_weight=0,2 > outputs/deepseek_${ds}_gate.log 2>&1
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --base "$base" --name deepseek_control "${S[@]}" --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","random","query","boost"' > outputs/deepseek_${ds}_control.log 2>&1
done
touch outputs/deepseek_sweeps_done.txt
