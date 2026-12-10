#!/bin/bash
# M3/M4 sweep on MuSiQue dev ($0, filter cached): evidence chains replace loose linked facts in the CE input.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
.venv/bin/python reproduce/sweep_retrieval.py --dataset musique --qa_llm_name gpt-6-luna --part dev --base none --name chain \
  --grid 'rerank_model_name="BAAI/bge-reranker-v2-m3"' --grid rerank_pool=20 --grid rerank_weight=0 --grid rerank_link_weight=2 \
  --grid rerank_chain_beam=4,8 --grid rerank_chain_depth=2,3 --grid rerank_chain_n=1,3 > outputs/chain_sweep_musique.log 2>&1
