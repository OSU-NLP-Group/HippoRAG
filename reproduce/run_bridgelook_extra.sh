#!/bin/bash
# Follow-ups 2, 3, 1, 5, 4 in that order, one process at a time; a step is skipped when its output exists and a failed step does not stop the others.
cd "$(dirname "$0")/.." || exit 1
set -a; source .env; set +a
export HF_HUB_OFFLINE=1
L=outputs/bridgelook_extra.log
run() {  # output file, then the arguments of bridgelook_extra.py
  out=$1; shift
  [ -f "$out" ] && return
  echo "=== $* $(date +%H:%M)" >> $L
  .venv/bin/python reproduce/bridgelook_extra.py "$@" >> $L 2>&1
  echo "=== exit $? $(date +%H:%M)" >> $L
}
for ds in musique 2wikimultihopqa hotpotqa; do run outputs/$ds/bridgelook_skel_summary_test.json skel --dataset $ds; done
run outputs/musique/bridgelook_p0x_dev.json p0x
for ds in musique 2wikimultihopqa hotpotqa; do run outputs/$ds/bridgelook_route_summary_dev.json route --dataset $ds --part dev; done
run outputs/bridgelook_route_choice.json choose
RULE=$(.venv/bin/python -c "import json; print(json.load(open('outputs/bridgelook_route_choice.json'))['rule'] or '')")
if [ -n "$RULE" ]; then
  for ds in musique 2wikimultihopqa hotpotqa; do run outputs/$ds/bridgelook_route_summary_test.json route --dataset $ds --part test; done
fi
run outputs/musique/bridgelook_split_summary_dev.json split --dataset musique --part dev
for ds in musique 2wikimultihopqa hotpotqa; do run outputs/$ds/bridgelook_split_summary_test.json split --dataset $ds --part test; done
for llm in glm deepseek; do
  for ds in musique 2wikimultihopqa hotpotqa; do
    A=frozen,alone; [ $ds = hotpotqa ] && A=frozen  # bridge-alone already loses 5 R@5 on HotpotQA, not worth paying to read it
    [ -n "$RULE" ] && A=$A,$RULE
    run outputs/$ds/bridgelook_read2_summary_test_$llm.json read2 --dataset $ds --llm $llm --lists $A
  done
done
echo done > outputs/bridgelook_extra_done.txt
