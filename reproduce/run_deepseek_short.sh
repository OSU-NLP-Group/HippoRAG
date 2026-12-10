#!/bin/bash
# Triple-augmented CE + the shared short-answer prompt with DeepSeek on the three test splits (the filter replies are cached; empty ones are re-asked). Compare with *_deepseek_link_test.jsonl.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
M=deepseek-ai/deepseek-v4.1-flash-1017
D=(--qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part test)
L=(--rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2 --qa_prompt short)
for ds in hotpotqa 2wikimultihopqa musique; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  .venv/bin/python main.py --dataset $ds "${X[@]}" "${D[@]}" "${L[@]}" --tag _deepseek_link_short_test > outputs/deepseek_${ds}_short.log 2>&1 || exit 1
done
touch outputs/deepseek_short_done.txt
