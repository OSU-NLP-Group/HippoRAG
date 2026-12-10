"""Figure 2: triple x bridge-state interaction for the 5 cross-encoders, dev (CI 95%) and test (CI 99%), read from saved p0y outputs.
Usage (from HippoRAG/): python reproduce/q1_audit/forest.py -> outputs/musique/q1_forest.{pdf,png}"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2] / "outputs/musique"
MODELS = [("v2m3", "", "bge-reranker-v2-m3"), ("large", "_large", "bge-reranker-large"), ("minilm", "_minilm", "MiniLM-L12"), ("jina", "_jina", "jina-reranker-v2"), ("monot5", "_monot5", "monoT5")]
test = json.load(open(R / "bridgelook_confirm_test.json"))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for k, (key, tag, name) in enumerate(MODELS):
    dev = json.load(open(R / f"bridgelook_p0y_dev{tag}.json"))["summary"]["interaction_shared"]
    tst = test[key]["interaction_shared_99"]
    for off, (m, lo, hi), col, lab in ((-0.14, dev, "#2E75B6", "dev, CI 95%"), (0.14, tst, "#C0504D", "test, CI 99%")):
        assert lo <= m <= hi
        ax.errorbar(m, k + off, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=3, ms=5, label=lab if k == 0 else None)
ax.axvline(0, color="k", lw=0.8)
ax.axvline(-10, color="gray", lw=0.8, ls="--")
ax.text(-10, -0.75, "gate: ≤ −10", fontsize=7, color="gray", ha="center")
ax.set_yticks(range(len(MODELS)), [m[2] for m in MODELS])
ax.invert_yaxis()
ax.set_xlabel("(sub+triples − sub) − (q+triples − q), hit@1 points")
ax.legend(fontsize=8, loc="lower right", frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(R / f"q1_forest.{ext}", dpi=200)
print("ok", R / "q1_forest.png")
