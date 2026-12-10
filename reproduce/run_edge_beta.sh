#!/bin/bash
# Query-weighted PPR edges (deterministic limit of ants without pheromone), dev only, $0 (filter cached).
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1  # reranker is cached; skip slow hub checks
L=(--qa_llm_name gpt-6-luna --part dev --base none --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2)
for ds in musique 2wikimultihopqa; do
  .venv/bin/python reproduce/sweep_retrieval.py --dataset $ds "${L[@]}" --name edge_beta --grid ppr_edge_beta=0,0.5,1,2,4 > outputs/edge_beta_${ds}.log 2>&1
done
