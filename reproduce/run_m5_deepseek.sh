#!/bin/bash
# M5 on dev with DeepSeek: the LLM selector picks 5 of the triple-augmented CE top-20, without vs with the filtered triples in its prompt.
# Waits for the queued DeepSeek HotpotQA rerun (one heavy process at a time). Selector replies are cached, so reruns are free.
cd "$(dirname "$0")/.." || exit 1
sleep 120
while pgrep -f "run_m2.sh|run_deepseek_dev_hotpot.sh" > /dev/null; do sleep 60; done
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
M=deepseek-ai/deepseek-v4.1-flash-1017
D=(--allow_llm --qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part dev --base none)
for ds in musique 2wikimultihopqa hotpotqa; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --name m5_deepseek \
    --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 \
    --grid select_top=20 --grid select_with_facts=false,true > outputs/m5_deepseek_${ds}.log 2>&1
done
touch outputs/m5_deepseek_done.txt
