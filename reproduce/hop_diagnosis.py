"""Why does the triple-augmented CE help 4-hop but not compositional/inference on 2Wiki test? ($0, offline)

For every gold passage: is it 'direct' (its title appears in the question) or a 'bridge' (it does not), does a filtered fact link to it
(link_diagnosis_test.json), and is it in the top-5 under PPR / plain CE / the triple-augmented CE.
Usage: .venv/bin/python reproduce/hop_diagnosis.py
"""
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402

sys.argv = [sys.argv[0], "--dataset", "2wikimultihopqa", "--part", "test"]
_, _, samples, queries, gold_docs, _ = runner.load_dataset(runner.parse_args())
typ = {s["id"]: s["type"] for s in samples}
out = Path("outputs/2wikimultihopqa")
diag = json.load(open(out / "link_diagnosis_test.json"))
sweep = json.load(open(out / "sweep_linktest_test.json"))
plain = next(v for k, v in sweep.items() if "rerank_weight=2 rerank_link_weight=0" in k)
link = next(v for k, v in sweep.items() if "rerank_weight=0 rerank_link_weight=2" in k)
base = sweep["base"]

rows = defaultdict(lambda: defaultdict(list))  # (type, role, linked?) -> {"base": [...], ...}
for s, q, golds in zip(samples, queries, gold_docs):
    i = s["id"]
    d = diag.get(i)
    if not d or not d["n_facts"]:
        continue  # empty filter: dense fallback, the CE never runs
    for k, g in enumerate(golds):
        role = "direct" if g.split("\n")[0].lower() in q.lower() else "bridge"
        in_pool = base[i][k] is not None and base[i][k] <= 20
        lk = d["linked_counts"].get(str(d["gold_ids"][k]), d["linked_counts"].get(d["gold_ids"][k], None))
        if not in_pool:
            continue  # outside the PPR top-20: the CE cannot move it
        key = (typ[i], role, "linked" if lk else "unlinked")
        for name, run in (("PPR", base), ("plain CE", plain), ("triple CE", link)):
            rows[key][name].append(run[i][k] is not None and run[i][k] <= 5)
print("type / role / linked | n | gold passage in top-5: PPR  plain CE  triple CE")
for key in sorted(rows):
    r = rows[key]; n = len(r["PPR"])
    print(f"{key[0]:18s} {key[1]:7s} {key[2]:9s} n={n:4d} | " + "  ".join(f"{100 * sum(r[m]) / n:5.1f}" for m in ("PPR", "plain CE", "triple CE")))
