#!/bin/bash
# Follow-up: does query-weighted PPR need more reach (higher damping) to matter? MuSiQue dev, $0.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/sweep_retrieval.py --dataset musique --qa_llm_name gpt-6-luna --part dev --base none --name edge_beta_damping \
  --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 \
  --grid damping=0.7,0.85 --grid ppr_edge_beta=0,2,4 > outputs/edge_beta_damping_musique.log 2>&1
