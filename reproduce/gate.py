"""Compare each point of a sweep_retrieval.py JSON with the point where KNOB=0: R@5 per hop, 95% CI, paired-bootstrap p.

Usage: .venv/bin/python reproduce/gate.py outputs/musique/sweep_<name>_dev.json KNOB
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduce.analyze_runs import paired_bootstrap  # noqa: E402

path, knob = sys.argv[1], sys.argv[2]
runs = json.load(open(path))
recall5 = lambda ranks: sum(r is not None and r <= 5 for r in ranks) / len(ranks)
points = {label: dict(kv.split("=", 1) for kv in label.split()) for label in runs if label != "base"}
ref = next(label for label, kv in points.items() if kv.get(knob) == "0")
ids = list(runs[ref])
groups = {"all": ids, **{f"{h}-hop": [i for i in ids if i[0] == str(h)] for h in (2, 3, 4)}}
groups["3+4-hop"] = groups["3-hop"] + groups["4-hop"]
groups = {name: gids for name, gids in groups.items() if gids}
rng = np.random.default_rng(0)
for label, kv in points.items():
    cells = []
    for name, gids in groups.items():
        diff = np.array([recall5(runs[label][i]) - recall5(runs[ref][i]) for i in gids])
        boot = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
        cells.append(f"{name} {100 * np.mean([recall5(runs[label][i]) for i in gids]):5.1f} ({100 * diff.mean():+5.1f} "
                     f"[{100 * np.percentile(boot, 2.5):+.1f},{100 * np.percentile(boot, 97.5):+.1f}] p{paired_bootstrap(diff)[1]:.3f})")
    print(f"{knob}={kv.get(knob)}: " + " | ".join(cells))
