"""Offline ($0) analysis of a stored run on test: (A) how often the filtered facts touch a gold passage and what that does to R@5, (B) why EM=0 although all gold passages are in the top-5.

A fact "touches" a passage when its subject or object string occurs in the passage text (a proxy: it does not check that the fact is true).
Usage: .venv/bin/python reproduce/error_analysis.py DATASET BASE.jsonl LINK.jsonl
"""
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402

dataset, base_path, link_path = sys.argv[1:4]
sys.argv = [sys.argv[0], "--dataset", dataset, "--part", "test"]
_, _, samples, _, gold_docs, _ = runner.load_dataset(runner.parse_args())
gold = {s["id"]: g for s, g in zip(samples, gold_docs)}


def rows(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        for k in ("filtered_facts", "gold_ranks"):
            if isinstance(r[k], str):
                r[k] = ast.literal_eval(r[k])
        out[r["id"]] = r
    return out


base, link = rows(base_path), rows(link_path)
r5 = lambda r: np.mean([x is not None and x <= 5 for x in r["gold_ranks"]])
cover, touch_frac, delta = {}, {}, {}
for i, r in link.items():
    if i not in base or i not in gold:
        continue
    texts = [g.lower() for g in gold[i]]
    facts = r["filtered_facts"]
    touches = [any(f[0].lower() in t or f[2].lower() in t for t in texts) for f in facts]
    cover[i] = np.mean([any(f[0].lower() in t or f[2].lower() in t for f in facts) for t in texts]) if facts else 0.0
    touch_frac[i] = np.mean(touches) if facts else float("nan")
    delta[i] = r5(r) - r5(base[i])
ids = list(cover)
print(f"== {dataset}: {len(ids)} questions")
print(f"questions with an empty filter: {sum(not link[i]['filtered_facts'] for i in ids)}; mean facts per question {np.mean([len(link[i]['filtered_facts']) for i in ids]):.1f}")
print(f"filtered facts touching a gold passage: {100 * np.nanmean([touch_frac[i] for i in ids]):.1f}%")
for name, sel in (("gold coverage 0 (no gold passage touched)", lambda c: c == 0), ("partial coverage", lambda c: 0 < c < 1), ("full coverage (every gold passage touched)", lambda c: c == 1)):
    g = [i for i in ids if sel(cover[i])]
    print(f"  {name}: {len(g)} questions, mean R@5 change link-base {100 * np.mean([delta[i] for i in g]) if g else float('nan'):+.1f}")
listed = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
full = [i for i in ids if link[i]["gold_ranks"] and all(x is not None and x <= 5 for x in link[i]["gold_ranks"])]
wrong = [i for i in full if float(link[i]["em"]) == 0]
cnt = Counter()
for i in wrong:
    pred, golds = norm(link[i]["answer"]), [norm(a) for a in listed(link[i]["gold_answers"])]
    if any(g and g in pred for g in golds):
        cnt["gold answer inside a longer prediction"] += 1
    elif any(pred and pred in g for g in golds):
        cnt["prediction inside the gold answer"] += 1
    elif re.search(r"not enough|insufficient|cannot|unknown|no information|not (stated|mentioned|provided)", link[i]["answer"].lower()):
        cnt["reader says the information is missing"] += 1
    elif float(link[i]["f1"]) >= 0.5:
        cnt["partial overlap (F1 >= 0.5)"] += 1
    else:
        cnt["different answer"] += 1
print(f"all gold passages in top-5: {len(full)} questions; of them EM=0: {len(wrong)}")
for k, v in cnt.most_common():
    print(f"  {k}: {v} ({100 * v / len(wrong):.0f}%)")
