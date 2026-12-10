"""Two-sided p-values with Holm correction and per-question wins/losses for the frozen BridgeLook-2 test runs, from saved files ($0, no GPU).

Usage (from HippoRAG/): .venv/bin/python reproduce/bridgelook_stats.py
Rows: plain HippoRAG 2 -> branch A (HippoRAG 2 + CE with triples + M2) -> BridgeLook-2.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce.analyze_runs import paired_bootstrap  # noqa: E402
import main as runner  # noqa: E402

RUNS = {"DeepSeek": ("", "deepseek-ai_deepseek-v4.1-flash-1017_deepseek"), "GLM": ("_glm", "zai-org_glm-5.3-flash_glm")}
DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, top = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out


assert [round(x, 3) for x in holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06]


def gold_of(ds):
    legacy = ["--adopt_legacy_openie", "true"] if ds == "musique" else []
    sys.argv = [sys.argv[0], "--dataset", ds, *legacy, "--part", "test"]
    _, _, samples, _, gold_docs, _ = runner.load_dataset(runner.parse_args())
    return {s["id"]: g for s, g in zip(samples, gold_docs)}


def row(llm, ds, metric, name, a, b):
    ids = list(a)
    d, p = paired_bootstrap([b[i] - a[i] for i in ids])
    return {"llm": llm, "ds": ds, "metric": metric, "cmp": name, "n": len(ids), "a": 100 * np.mean(list(a.values())), "b": 100 * np.mean([b[i] for i in ids]),
            "delta": 100 * d, "p": p, "win": sum(b[i] > a[i] for i in ids), "loss": sum(b[i] < a[i] for i in ids)}


rows = []
for ds in DATASETS:
    gold = gold_of(ds)
    text = {d["idx"]: d["passage"] for d in json.load(open(ROOT / f"outputs/{ds}/openie_results_ner_gpt-4o-mini.json", encoding="utf-8"))["docs"]}
    of_id = {t: i for i, t in enumerate(text.values())}
    for llm, (tag, run) in RUNS.items():
        top5 = json.load(open(ROOT / f"outputs/{ds}/bridgelook_top5_test{tag}.json"))
        read = json.load(open(ROOT / f"outputs/{ds}/bridgelook_read_test{tag}.json"))["rows"]
        plain = {o["id"]: o for o in map(json.loads, open(ROOT / f"outputs/{ds}/per_question_hipporag_{run}_base_test.jsonl"))}
        ids = list(gold)
        assert set(ids) == set(plain) == set(top5["base"]), (ds, llm)
        rec = lambda lst, i: np.mean([of_id.get(g) in lst[i] for g in gold[i]])
        r_plain = {i: np.mean([r is not None and r <= 5 for r in plain[i]["gold_ranks"]]) for i in ids}
        r_a = {i: rec(top5["base"], i) for i in ids}
        r_b = {i: rec(top5["bridgelook"], i) for i in ids}
        rows += [row(llm, ds, "R@5", "A->BL", r_a, r_b), row(llm, ds, "R@5", "plain->A", r_plain, r_a), row(llm, ds, "R@5", "plain->BL", r_plain, r_b)]
        for m, key in (("EM", "em"), ("F1", "f1")):
            pl = {i: plain[i][key] for i in ids}
            a = {i: read["base"][i][key] for i in ids}
            b = {i: read["bridgelook"][i][key] for i in ids}
            rows += [row(llm, ds, m, "A->BL", a, b), row(llm, ds, m, "plain->BL", pl, b)]

# one Holm family per metric group and comparison: what the paper would claim together
fam = {}
for r in rows:
    fam.setdefault(("R@5" if r["metric"] == "R@5" else "EM/F1", r["cmp"]), []).append(r)
for group in fam.values():
    for r, h in zip(group, holm([r["p"] for r in group])):
        r["p_holm"] = h
for r in rows:
    print(f"{r['llm']:<9}{r['ds']:<17}{r['metric']:<4}{r['cmp']:<10} {r['a']:5.1f} -> {r['b']:5.1f} ({r['delta']:+.1f}) p={r['p']:.4f} holm={r['p_holm']:.4f} W/L {r['win']}/{r['loss']}")
json.dump(rows, open(ROOT / "outputs/bridgelook_stats_test.json", "w"), indent=1, default=float)
