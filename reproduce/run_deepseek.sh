#!/bin/bash
# HippoRAG 2 baseline vs triple-augmented CE with DeepSeek as the online LLM (filter + reader), test split, one process at a time.
# Stops at the first failure and, after the first baseline, if too many replies are empty.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
M=deepseek-ai/deepseek-v4.1-flash-1017
D=(--qa_llm_base_url https://api-sf1.deploy.com/api/v1 --qa_llm_api_key_env DEPLOY_API_KEY --qa_llm_name $M --qa_max_new_tokens 8192 --part test)
L=(--rerank_model_name BAAI/bge-reranker-v2-m3 --rerank_pool 20 --rerank_weight 0 --rerank_link_weight 2)
S=(--grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20)
for ds in musique 2wikimultihopqa hotpotqa; do
  X=(); [ $ds = musique ] && X=(--adopt_legacy_openie true)
  .venv/bin/python main.py --dataset $ds "${X[@]}" "${D[@]}" --tag _deepseek_base_test > outputs/deepseek_${ds}_base.log 2>&1 || exit 1
  base=$(ls outputs/$ds/per_question_*deepseek*_deepseek_base_test.jsonl | head -1)
  .venv/bin/python - "$base" <<'P' || exit 2
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not str(r["answer"]).strip() for r in rows) / len(rows)
print("empty answers:", round(100 * empty, 1), "%", len(rows), "rows")
sys.exit(1 if empty > 0.10 else 0)
P
  .venv/bin/python main.py --dataset $ds "${X[@]}" "${D[@]}" "${L[@]}" --tag _deepseek_link_test > outputs/deepseek_${ds}_link.log 2>&1 || exit 1
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --base "$base" --name deepseek_gate "${S[@]}" --grid rerank_weight=0,2 --grid rerank_link_weight=0,2 > outputs/deepseek_${ds}_gate.log 2>&1
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${X[@]}" "${D[@]}" --base "$base" --name deepseek_control "${S[@]}" --grid rerank_weight=0 --grid rerank_link_weight=2 --grid 'rerank_link_control="","random","query","boost"' > outputs/deepseek_${ds}_control.log 2>&1
done
touch outputs/deepseek_done.txt
