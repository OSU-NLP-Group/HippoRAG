#!/bin/bash
# Gates 1-3 on other zero-shot rerankers, one process at a time; only a model that passes gate 1 goes on to gates 2 and 3.
# Usage: run_panel.sh <tag>=<hf name> ...   Finished outputs are skipped.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
DS=${DS:-musique}; PART=${PART:-dev}  # 2Wiki: DS=2wikimultihopqa PART=all
L=outputs/bridgelook_panel_$DS.log
for item in "$@"; do
  tag=${item%%=*}; name=${item#*=}
  export BL_CE=$name BL_CE_TAG=_$tag
  for step in ${STEPS:-p0y p0z p0w}; do
    [ -f outputs/$DS/bridgelook_${step}_${PART}_$tag.json ] && [ $step != p0y ] && continue
    if [ $step = p0y ] && [ -f outputs/$DS/bridgelook_p0y_${PART}_$tag.json ]; then
      grep -q '"pass": true' outputs/$DS/bridgelook_p0y_${PART}_$tag.json || break
      continue
    fi
    echo "=== $tag $step $(date +%H:%M)" >> $L
    .venv/bin/python reproduce/bridgelook_extra.py $step --dataset $DS --part $PART >> $L 2>&1
    code=$?
    echo "=== $tag $step exit $code $(date +%H:%M)" >> $L
    [ $step = p0y ] && [ $code -ne 0 ] && break  # failed gate 1 or crashed: the next model
  done
done
