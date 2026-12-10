#!/bin/bash
# Re-run the DeepSeek dev pass for HotpotQA (the first run stopped on a gateway reply without choices). Waits for the M2 sweep.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f run_m2.sh > /dev/null; do sleep 60; done
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
M=deepseek-ai/deepseek-v4.1-flash-1017
.venv/bin/python reproduce/sweep_retrieval.py --dataset hotpotqa --allow_llm --qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY \
  --qa_llm_name $M --qa_max_new_tokens 8192 --part dev --base none --name deepseek_dev \
  --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 > outputs/deepseek_dev_hotpotqa.log 2>&1
