#!/bin/bash
# DeepSeek as the online LLM on dev: fills the filter cache (--allow_llm pays only for misses) and gives DeepSeek dev baselines
# (plain PPR and triple-augmented CE) for the later M5 selector runs. Waits for a running chain sweep: one heavy process at a time.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f run_chain_sweep.sh > /dev/null; do sleep 60; done
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
M=deepseek-ai/deepseek-v4.1-flash-1017
D=(--allow_llm --qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part dev --base none)
for ds in musique 2wikimultihopqa hotpotqa; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --name deepseek_dev \
    --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 > outputs/deepseek_dev_${ds}.log 2>&1
done
touch outputs/deepseek_dev_done.txt
