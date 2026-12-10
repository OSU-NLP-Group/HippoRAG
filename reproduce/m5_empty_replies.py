"""M5 analysis: R@5 of the DeepSeek selector (without/with filtered triples) vs link CE, split by whether the selector replied.

Usage: .venv/bin/python reproduce/m5_empty_replies.py <dataset>  (after reproduce/run_m5_deepseek.sh)
"""
# Map "Empty LLM reply" warnings to question positions via the progress bar, then compare configs on questions the selector answered.
import json, re, sys
import numpy as np
sys.path.insert(0, "reproduce")
from analyze_runs import paired_bootstrap
ds = sys.argv[1]
text = open(f"outputs/m5_deepseek_{ds}.log").read().replace("\r", "\n")
section, done, empty = -1, 0, {}
for line in text.split("\n"):
    if "Retrieving:   0%" in line and "| 0/" in line:
        section += 1; done = 0
    m = re.search(r"\| (\d+)/\d+ \[", line)
    if m: done = int(m.group(1))
    if "Empty LLM reply" in line:
        empty.setdefault(section, []).append(done)
print({s: len(v) for s, v in empty.items()})
ref = json.load(open(f"outputs/{ds}/sweep_deepseek_dev_dev.json"))
m5 = json.load(open(f"outputs/{ds}/sweep_m5_deepseek_dev.json"))
key = lambda d, end: next(k for k in d if k.endswith(end))
ce, a, b = ref[key(ref, "link_weight=2")], m5[key(m5, "facts=False")], m5[key(m5, "facts=True")]
ids = list(a)
ea, eb = {ids[i] for i in empty.get(1, [])}, {ids[i] for i in empty.get(2, [])}
r = lambda ranks: sum(x is not None and x <= 5 for x in ranks) / len(ranks)
print(f"empty nofacts {len(ea)} facts {len(eb)} both {len(ea & eb)}")
# sanity: an empty reply falls back to CE order, so its top-5 golds must match the CE run
print("empty nofacts but top-5 differs from CE:", sum(r(a[i]) != r(ce[i]) for i in ea), "| empty facts but differs:", sum(r(b[i]) != r(ce[i]) for i in eb))
for name, keep in [("both answered", [i for i in ids if i not in ea | eb]), ("nofacts answered", [i for i in ids if i not in ea])]:
    for x, y, lx, ly in [(ce, a, "ce", "m5"), (a, b, "m5", "m5f")]:
        d, p = paired_bootstrap([r(y[i]) - r(x[i]) for i in keep])
        print(f"{name} n={len(keep)}: {lx} {100*np.mean([r(x[i]) for i in keep]):.1f} -> {ly} {100*np.mean([r(y[i]) for i in keep]):.1f} ({100*d:+.1f}, p={p:.3f})")
