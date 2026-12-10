#!/bin/bash
# Waits for the downloads and for the first panel chain, then runs the two larger models.
cd "$(dirname "$0")/.." || exit 1
until grep -q '^done' outputs/download_panel.log || ! pgrep -f download_panel.py > /dev/null; do sleep 30; done
while pgrep -f 'run_panel.sh minilm' > /dev/null; do sleep 30; done
bash reproduce/run_panel.sh jina=jinaai/jina-reranker-v2-base-multilingual large=BAAI/bge-reranker-large
echo done > outputs/bridgelook_panel_done.txt
