#!/bin/bash
# GLM-5.3-Flash as the online LLM (filter + reader), test split, one process at a time: HippoRAG 2 baseline, triple-augmented CE
# (original prompt). Empty reader answers (GLM returns empty text on ~15% of MuSiQue) count as wrong; check them in the per-question files.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
M=zai-org/glm-5.3-flash
D=(--qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part test)
L=(--rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2)
for ds in musique 2wikimultihopqa hotpotqa; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  .venv/bin/python main.py --dataset $ds "${X[@]}" "${D[@]}" --tag _glm_base_test > outputs/glm_${ds}_base.log 2>&1 || exit 1
  .venv/bin/python main.py --dataset $ds "${X[@]}" "${D[@]}" "${L[@]}" --tag _glm_link_test > outputs/glm_${ds}_link.log 2>&1 || exit 1
done
touch outputs/glm_test_done.txt
