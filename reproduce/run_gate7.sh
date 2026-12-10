#!/bin/bash
# Gate 7: p0y on MuSiQue test for the five rerankers, then the 99% CI decision; thresholds fixed before the run.
cd "$(dirname "$0")/.." || exit 1
DS=musique PART=test STEPS=p0y bash reproduce/run_panel.sh v2m3=BAAI/bge-reranker-v2-m3 minilm=cross-encoder/ms-marco-MiniLM-L-12-v2 jina=jinaai/jina-reranker-v2-base-multilingual monot5=castorini/monot5-base-msmarco large=BAAI/bge-reranker-large
set -a; source .env; set +a
HF_HUB_OFFLINE=1 .venv/bin/python reproduce/bridgelook_extra.py confirm >> outputs/bridgelook_panel_musique.log 2>&1
echo "exit $?" > outputs/bridgelook_gate7_done.txt
