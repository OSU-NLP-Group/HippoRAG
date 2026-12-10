"""Error analysis of the gate-1 rows (p0y), $0, CPU only, no new CE calls. Descriptive: dev was used for exploration, test is report-only.
Usage (from HippoRAG/): python reproduce/q1_audit/errors.py > outputs/musique/q1_errors.txt"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "reproduce"))
from bridgelook_extra import cluster_ci  # noqa: E402

docs = json.load(open(R / "outputs/musique/openie_results_ner_gpt-4o-mini.json"))["docs"]
text = [d["passage"] for d in docs]
low = [t.lower() for t in text]
id_of = {t: i for i, t in enumerate(text)}
S = {str(s["id"]): s for s in json.load(open(R / "reproduce/dataset/musique.json"))}
LUNA = {"dev": "per_question_hipporag_gpt-6-luna_short_dev.jsonl", "test": "per_question_hipporag_gpt-6-luna_short_test.jsonl"}
FILES = {"dev": {"v2m3": "", "large": "_large", "minilm": "_minilm", "jina": "_jina", "monot5": "_monot5"},
         "test": {m: f"_{m}" for m in ("v2m3", "large", "minilm", "jina", "monot5")}}


def gid(s, h):
    p = s["paragraphs"][h["paragraph_support_idx"]]
    return id_of.get(p["title"] + "\n" + p["paragraph_text"])


def has(fact, value):
    return value and value.lower() in fact.lower()


def annotate(r, facts):
    """Which step do the shared facts describe? next = name the answer of this hop; bridge = name only the bridge."""
    s = S[r["id"]]
    hops = s["question_decomposition"]
    golds = [gid(s, h) for h in hops]
    k = golds.index(r["prev_gold"])
    bridge, ans = str(hops[k]["answer"]), str(hops[r["hop"]]["answer"])
    fs = [" ".join(t) for t in facts][:3]
    r["n_hop"] = len(hops)
    r["facts_kind"] = "none" if not fs else "next" if any(has(f, ans) for f in fs) else "bridge" if any(has(f, bridge) for f in fs) else "other"
    ents = {x.lower() for t in facts[:3] for x in (t[0], t[2]) if len(x) >= 4}
    top = r["sub_shared_top"]["pid"]
    r["lost_to"] = ("prev_gold" if top == r["prev_gold"] else "other_gold" if top in golds else
                    "fact_entity" if any(e in low[top] for e in ents) else "other")
    r["bridge"], r["ans"], r["facts"], r["golds"] = bridge, ans, fs, golds
    return r


def load(part, tag):
    f = json.load(open(R / f"outputs/musique/bridgelook_p0y_{part}{tag}.json"))["rows"]
    luna = {o["id"]: [[str(x) for x in t] for t in (o.get("filtered_facts") or [])] for o in map(json.loads, open(R / f"outputs/musique/{LUNA[part]}"))}
    return [annotate(r, luna.get(r["id"], [])) for r in f if r["reach"]]


def ci(v, ids):
    m, lo, hi = cluster_ci(v, ids)
    return f"{m:+.1f} [{lo:+.1f}; {hi:+.1f}]"


def inter(L):
    h = lambda f: np.array([100.0 * (r[f] == 1) for r in L])
    return (h("sub_shared") - h("sub")) - (h("q_shared") - h("q")), h("sub_shared") - h("sub"), h("q_shared") - h("q")


def report(part, model, L):
    print(f"\n=== {part} / {model}: {len(L)} links, {len({r['id'] for r in L})} questions")
    lost = [r for r in L if r["sub"] == 1 and r["sub_shared"] != 1]
    won = [r for r in L if r["sub"] != 1 and r["sub_shared"] == 1]
    lost_r = [r for r in L if r["sub"] == 1 and r["sub_shared_random"] != 1]
    print(f"A. sub -> sub_shared: lost {len(lost)}, won {len(won)}; random control lost {len(lost_r)}")
    c = Counter(r["lost_to"] for r in lost)
    print("   new rank-1 on lost links:", {k: f"{v} ({100 * v / max(1, len(lost)):.0f}%)" for k, v in c.most_common()})
    if lost:
        dg = np.median([r["sub_shared_top"]["gold_score"] - r["sub_top"]["gold_score"] for r in lost])
        dt = np.median([r["sub_shared_top"]["score"] - r["sub_top"]["score"] for r in lost])
        print(f"   median score change on lost links: gold {dg:+.2f}, rank-1 {dt:+.2f} (CE units)")
    print("B. interaction (sub_shared - sub) - (q_shared - q) and sub-row effect, by stratum, cluster CI 95%")
    for name, key in (("facts describe", "facts_kind"), ("hop index", "hop"), ("question hops", "n_hop")):
        for v in sorted({r[key] for r in L}, key=str):
            G = [r for r in L if r[key] == v]
            if len(G) < 15:
                print(f"   {name}={v}: n={len(G)} (too few)")
                continue
            i, sub, q = inter(G)
            ids = [r["id"] for r in G]
            print(f"   {name}={v}: n={len(G)}  interaction {ci(i, ids)}  sub-row {ci(sub, ids)}  q-row {ci(q, ids)}")
    return {(r["id"], r["hop"], r["prev_gold"]): r for r in lost}


if __name__ == "__main__":
    examples = {}
    for part, tags in FILES.items():
        lost_sets = {}
        for model, tag in tags.items():
            lost_sets[model] = report(part, model, load(part, tag))
        allk = set.intersection(*(set(x) for x in lost_sets.values()))
        anyk = set.union(*(set(x) for x in lost_sets.values()))
        print(f"\nC. {part}: links lost by all 5 models {len(allk)}, by at least one {len(anyk)}")
        examples[part] = [lost_sets["v2m3"][k] for k in sorted(allk, key=str)]
    print("\nD. examples (dev, lost by all 5 models, bge-v2-m3 rank-1 shown)")
    for r in [r for r in examples["dev"] if r["lost_to"] == "prev_gold"][:2] + [r for r in examples["dev"] if r["lost_to"] == "fact_entity"][:2]:
        s = S[r["id"]]
        sub = re.sub(r"#(\d+)", lambda m: str(s["question_decomposition"][int(m.group(1)) - 1]["answer"]), s["question_decomposition"][r["hop"]]["question"])
        print(f"\n-- {r['id']} hop {r['hop']} lost_to={r['lost_to']} facts={r['facts_kind']}")
        print("   Q:", s["question"])
        print("   sub:", sub, "| bridge:", r["bridge"], "| answer:", r["ans"])
        print("   shared facts:", r["facts"])
        print("   gold:", text[r["gold"]][:160].replace("\n", " | "))
        print("   new rank-1:", text[r["sub_shared_top"]["pid"]][:160].replace("\n", " | "))
