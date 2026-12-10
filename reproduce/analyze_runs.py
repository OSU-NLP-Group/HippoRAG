"""Compare per-question results of two runs on MuSiQue, split by dev/test and hop.

Usage: .venv/bin/python reproduce/analyze_runs.py BASE.jsonl NEW.jsonl [--split reproduce/dataset/musique_split.json]
"""
import argparse
import json

import numpy as np


def load(path):
    with open(path, encoding="utf-8") as file:
        return {row["id"]: row for row in map(json.loads, file)}


def recall_at(row, k):
    ranks = row["gold_ranks"]
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def paired_bootstrap(diffs, n=10000, seed=0):
    """Two-sided p-value for mean(diffs) != 0: share of resamples, centred on the observed mean, at least as far from 0 as it."""
    diffs = np.asarray(diffs, dtype=float)
    observed = diffs.mean()
    if observed == 0:
        return 0.0, 1.0
    means = diffs[np.random.default_rng(seed).integers(0, len(diffs), (n, len(diffs)))].mean(axis=1)
    return observed, float(np.mean(np.abs(means - observed) >= abs(observed)))


def summary(rows):
    return {
        "n": len(rows),
        "R@2": 100 * sum(recall_at(r, 2) for r in rows) / len(rows),
        "R@5": 100 * sum(recall_at(r, 5) for r in rows) / len(rows),
        "all_gold@5": 100 * sum(recall_at(r, 5) == 1 for r in rows) / len(rows),
        "EM": 100 * sum(r["em"] for r in rows) / len(rows),
        "F1": 100 * sum(r["f1"] for r in rows) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--split", default="reproduce/dataset/musique_split.json")
    args = parser.parse_args()
    base, new = load(args.base), load(args.new)
    common = base.keys() & new.keys()
    if common != base.keys() or common != new.keys():
        print(f"comparing the {len(common)} questions both runs cover")
    base, new = {i: base[i] for i in common}, {i: new[i] for i in common}
    split = json.load(open(args.split))
    groups = {"all": list(base)}
    for part in ("dev", "test"):
        groups[part] = [i for i in split[part] if i in common]
        for hop in (2, 3, 4):
            groups[f"{part} {hop}-hop"] = [i for i in groups[part] if i.startswith(f"{hop}hop")]
    groups = {name: ids for name, ids in groups.items() if ids}

    print(f"{'group':<12}{'n':>5} | {'metric':<10}{'base':>7}{'new':>7}{'delta':>7}{'p':>7}")
    for name, ids in groups.items():
        sb, sn = summary([base[i] for i in ids]), summary([new[i] for i in ids])
        for metric, key in (("R@5", lambda r: recall_at(r, 5)), ("F1", lambda r: r["f1"])):
            delta, p = paired_bootstrap([key(new[i]) - key(base[i]) for i in ids])
            print(f"{name:<12}{len(ids):>5} | {metric:<10}{sb[metric]:>7.1f}{sn[metric]:>7.1f}{100 * delta:>+7.1f}{p:>7.3f}")
        print(f"{'':<17} | {'all_gold@5':<10}{sb['all_gold@5']:>7.1f}{sn['all_gold@5']:>7.1f}   EM {sb['EM']:.1f} -> {sn['EM']:.1f}")

    ids = list(base)
    win = sum(new[i]["em"] > base[i]["em"] for i in ids)
    lose = sum(new[i]["em"] < base[i]["em"] for i in ids)
    print(f"\nEM fixes/breaks (new vs base): {win}/{lose}")
    for label, run in (("base", base), ("new", new)):
        full = [r for r in run.values() if recall_at(r, 5) == 1]
        wrong = sum(r["em"] == 0 for r in full)
        fallback = [r for r in run.values() if r.get("dense_fallback")]
        print(f"{label}: all gold in top-5 but EM=0: {wrong}/{len(full)}"
              + (f"; dense fallback {len(fallback)} (EM {100 * sum(r['em'] for r in fallback) / len(fallback):.1f})" if fallback else ""))


if __name__ == "__main__":
    main()
