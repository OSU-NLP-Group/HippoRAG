"""BridgeLook-2 follow-ups for the paper; none of these changes the frozen test config.

Usage (from HippoRAG/), one GPU process at a time:
  bridgelook_extra.py skel  --dataset D           # gold / broken skeletons in the frozen bridge branch, test, GPU only, report-only
  bridgelook_extra.py p0x                         # P0 2x2 and length controls, MuSiQue dev, GPU only
  bridgelook_extra.py p0y                         # gate 1: same triple source in both rows, MuSiQue dev, GPU only
  bridgelook_extra.py p0z                         # gate 2: positive control and masks on the appended triples, MuSiQue dev, GPU only
  bridgelook_extra.py p0w                         # gate 3: predicted and wrong bridges, MuSiQue dev, GPU only
  bridgelook_extra.py route --dataset D --part dev  # routing rules on dev (gate below, fixed before the run)
  bridgelook_extra.py choose                      # applies the routing gate to the dev results of the three datasets
  bridgelook_extra.py route --dataset D --part test # chosen rule on test: NOT a clean test, bridge-alone results were already seen there
  bridgelook_extra.py split --dataset D --part P  # separate planner call instead of the merged filter call (paid)
  bridgelook_extra.py read2 --dataset D --llm L --lists a,b  # EM/F1 of saved top-5 lists on test (paid)
"""
import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
from bridgelook import DEEPSEEK, Reader, bridge_branch, bridge_spans, links, merge_lists, parse_hops, same, snap  # noqa: E402
from skelbind import GO, STOP, Index, Models, dev_samples, fill, refs, r_at  # noqa: E402
from reproduce.analyze_runs import paired_bootstrap  # noqa: E402
import main as runner  # noqa: E402

BASE_URL = "https://api-sf1.deploy.com/api/v1"
LLMS = {"deepseek": DEEPSEEK, "glm": "zai-org/glm-5.3-flash"}
SHORT = {"musique": "musique", "2wikimultihopqa": "2wiki", "hotpotqa": "hotpot"}
CE_TAG = os.environ.get("BL_CE_TAG", "")  # outputs of another reranker get a suffix
TAU = 0.75  # reader score of the weakest bridge; one threshold for all datasets, a per-dataset median could not be deployed


def dump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load(ds, part):
    sys.argv = [sys.argv[0], "--dataset", ds, "--part", part]
    _, _, samples, queries, gold_docs, gold_answers = runner.load_dataset(runner.parse_args())
    return samples, queries, gold_docs, gold_answers


def ranks_of(idx, samples, gold_docs, lists):
    out = {}
    for s, g in zip(samples, gold_docs):
        pos = {p: k for k, p in enumerate(lists[s["id"]], start=1)}
        out[s["id"]] = [pos.get(idx.id_of_text.get(x)) for x in g]
    return out


def groups_of(ds, ids):
    g = {"all": ids}
    if ds == "musique":
        g["3+4-hop"] = [i for i in ids if i.startswith(("3hop", "4hop"))]
    return g


def report(ds, label, new, ref, ids):
    """R@5 and full@5 of new vs ref, two-sided, with the number of questions that got better and worse."""
    res = {}
    for g, gi in groups_of(ds, ids).items():
        a, b = [r_at(ref[i]) for i in gi], [r_at(new[i]) for i in gi]
        fa, fb = [float(x == 1) for x in a], [float(x == 1) for x in b]
        d, p = paired_bootstrap(np.array(b) - np.array(a))
        fd, fp = paired_bootstrap(np.array(fb) - np.array(fa))
        res[g] = {"n": len(gi), "r5_ref": 100 * np.mean(a), "r5_new": 100 * np.mean(b), "delta": 100 * d, "p": p, "full_ref": 100 * np.mean(fa), "full_new": 100 * np.mean(fb),
                  "full_delta": 100 * fd, "full_p": fp, "win": sum(y > x for x, y in zip(a, b)), "loss": sum(y < x for x, y in zip(a, b))}
        o = res[g]
        print(f"{SHORT[ds]} {label} {g} n={o['n']}: R@5 {o['r5_ref']:.1f} -> {o['r5_new']:.1f} ({o['delta']:+.1f}, p={p:.4f}) W/L {o['win']}/{o['loss']}; "
              f"full@5 {o['full_ref']:.1f} -> {o['full_new']:.1f} ({o['full_delta']:+.1f}, p={fp:.4f})", flush=True)
    return res


# ---------------------------------------------------------------- #2 gold and broken skeletons

def broken(ids, hops, questions):
    """Skeletons that keep the branch running but carry less or wrong information."""
    rng = random.Random(0)
    shuffled = {i: rng.sample(hops[i], len(hops[i])) if hops.get(i) else None for i in ids}
    perm = ids[1:] + ids[:1]  # a derangement: every question gets the skeleton of another one
    return {"shuffled": shuffled, "other_question": {i: hops.get(j) for i, j in zip(ids, perm)}, "question_only": {i: [questions[i]] for i in ids}}


def skel(args):
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    samples, queries, gold_docs, _ = load(ds, "test")
    samples, queries, gold_docs = samples[:args.limit], queries[:args.limit], gold_docs[:args.limit]
    d1 = json.load(open(out_dir / "bridgelook_d1_test.json"))
    ids = [s["id"] for s in samples]
    variants = broken(ids, d1["hops"], dict(zip(ids, queries)))
    if ds == "musique":  # only MuSiQue has gold decompositions
        variants = {"gold": {s["id"]: [h["question"] for h in s["question_decomposition"]] for s in samples}, **variants}
    path = out_dir / "bridgelook_skel_test.json"
    saved = json.load(open(path)) if path.exists() and not args.limit else {}
    full = json.load(open(out_dir / "bridgelook_abl_test.json"))["full"]
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    res = {}
    frozen = ranks_of(idx, samples, gold_docs, {i: merge_lists(d1["A_new"][i], full[i], None, 0, False) for i in ids})
    alone = ranks_of(idx, samples, gold_docs, full)
    for name, sk in variants.items():
        if name not in saved:
            saved[name] = bridge_branch(idx, mdl, reader, vec, samples, d1["A_new"], sk)[0]
            if not args.limit:
                dump(saved, path)
        merged = ranks_of(idx, samples, gold_docs, {i: merge_lists(d1["A_new"][i], saved[name][i], None, 0, False) for i in ids})
        res[name] = {"merged": report(ds, f"SKEL {name} merged vs DeepSeek skeleton", merged, frozen, ids),
                     "alone": report(ds, f"SKEL {name} alone vs DeepSeek alone", ranks_of(idx, samples, gold_docs, saved[name]), alone, ids)}
    if ds == "musique":  # is the gain lost when the DeepSeek skeleton has the wrong structure?
        struct = lambda hs: [tuple(sorted(refs(h))) for h in hs]
        ok = {s["id"]: bool(d1["hops"].get(s["id"])) and struct(d1["hops"][s["id"]]) == struct([h["question"] for h in s["question_decomposition"]]) for s in samples}
        a_old = ranks_of(idx, samples, gold_docs, d1["A_old"])
        for flag in (True, False):
            gi = [i for i in ids if ok[i] == flag and i.startswith(("3hop", "4hop"))]
            if gi:
                res[f"structure_{flag}"] = report(ds, f"SKEL frozen vs A, 3+4-hop, DeepSeek structure correct={flag}", frozen, a_old, gi)
    if not args.limit:
        dump(res, out_dir / "bridgelook_skel_summary_test.json")
    return GO


# ---------------------------------------------------------------- #3 P0 2x2 and length controls

def padded(idx, all_triples, base, facts, seed):
    """Real facts, facts of random passages, and neutral filler, all cut to the same number of characters."""
    if not facts:
        return base, base, base
    real = "; ".join(facts)
    rng = random.Random(seed)
    rand = ""
    while len(rand) < len(real):
        rand += " ".join(rng.choice(idx.triples[rng.choice(all_triples)])) + "; "
    return base + "\nRelated facts: " + real, base + "\nRelated facts: " + rand[:len(real)], base + "\nRelated facts: " + ("none; " * (len(real) // 6 + 1))[:len(real)]


def cluster_ci(values, groups, n=5000, seed=0, level=95):
    """Mean and CI when whole questions are resampled: links of one question are not independent."""
    values, keys = np.asarray(values, dtype=float), sorted(set(groups))
    pos = {g: k for k, g in enumerate(keys)}
    at = np.array([pos[g] for g in groups])
    tot, cnt = np.bincount(at, values, len(keys)), np.bincount(at, minlength=len(keys))
    draw = np.random.default_rng(seed).integers(0, len(keys), (n, len(keys)))
    boot = tot[draw].sum(1) / cnt[draw].sum(1)
    tail = (100 - level) / 2
    return float(values.mean()), float(np.percentile(boot, tail)), float(np.percentile(boot, 100 - tail))


assert cluster_ci([1.0, 1.0, 1.0], ["a", "a", "b"]) == (1.0, 1.0, 1.0)


def mech_part(ds, part):
    return "all" if ds == "2wikimultihopqa" else part  # 2Wiki: dev and test together, only the frozen system config was ever chosen on its test split


LUNA = {("musique", "dev"): ["per_question_hipporag_gpt-6-luna_short_dev.jsonl"], ("musique", "test"): ["per_question_hipporag_gpt-6-luna_short_test.jsonl"],
        ("2wikimultihopqa", "all"): ["per_question_hipporag_gpt-6-luna_read20_dev.jsonl", "per_question_hipporag_gpt-6-luna_test.jsonl"]}


def mech_samples(ds, limit=None, part="dev"):
    """Questions with gold hops for the mechanism study. 2Wiki: compositional and inference questions whose two evidence triples chain
    (A r1 B, B r2 C), turned into MuSiQue-style hops with template sub-questions; the gold passages are the corpus passages titled A and B."""
    if ds == "musique":
        samples, queries, _, _ = load(ds, part)
        return samples[:limit], queries[:limit]
    text = {c["title"]: c["text"] for c in json.load(open(ROOT / f"reproduce/dataset/{ds}_corpus.json"))}
    samples = []
    for x in json.load(open(ROOT / f"reproduce/dataset/{ds}.json")):
        ev = x["evidences"]
        if x["type"] not in ("compositional", "inference") or len(ev) != 2 or ev[0][2] != ev[1][0] or ev[0][0] not in text or ev[1][0] not in text:
            continue
        (a, r1, b), (_, r2, c) = ev
        samples.append({"id": x["id"], "question": x["question"], "paragraphs": [{"title": a, "paragraph_text": text[a]}, {"title": b, "paragraph_text": text[b]}],
                        "question_decomposition": [{"question": f"What is the {r1} of {a}?", "answer": b, "paragraph_support_idx": 0},
                                                   {"question": f"What is the {r2} of #1?", "answer": c, "paragraph_support_idx": 1}]})
    samples = samples[:limit]
    return samples, [s["question"] for s in samples]


def luna_facts(ds, part):
    """Facts kept by the Luna filter per question, saved by earlier runs (no new LLM calls)."""
    out = {}
    for f in LUNA[ds, mech_part(ds, part)]:
        for o in map(json.loads, open(ROOT / f"outputs/{ds}/{f}")):
            out[o["id"]] = [[str(x) for x in t] for t in (o.get("filtered_facts") or [])]
    return out


def p0x(args):
    """Same links and candidates as skelbind.p0. Structure (question / sub-question) x entity (absent / filled), then real, random and neutral text of the same length."""
    ds = "musique"
    idx, mdl = Index(ds), Models()
    vec = mdl.passage_vectors(idx)
    samples, queries, _ = dev_samples(ds, args.limit)
    filtered = {o["id"]: [[str(x) for x in t] for t in (o.get("filtered_facts") or [])]  # Luna filter: mode 1 input without new LLM calls
                for o in map(json.loads, open(ROOT / "outputs/musique/per_question_hipporag_gpt-6-luna_short_dev.jsonl"))}
    all_triples = [i for i, t in enumerate(idx.triples) if t]

    forms = ["q", "q_entity", "sub_placeholder", "sub_filled", "q_facts", "q_facts_shared", "q_random", "q_neutral", "sub_facts", "sub_random", "sub_neutral"]
    rows = []
    for s, q in zip(samples, queries):
        hops = s["question_decomposition"]
        gid = [idx.id_of_text.get(s["paragraphs"][h["paragraph_support_idx"]]["title"] + "\n" + s["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]) for h in hops]
        qv = mdl.query(q)
        top20 = np.argsort(-(vec @ qv))[:20].tolist()
        for i, h in enumerate(hops):
            for k in refs(h["question"]):
                if not 0 <= k < i or gid[i] is None:
                    continue
                bridge = str(hops[k]["answer"]).lower()
                cand = sorted(set(sorted(idx.with_value(bridge), key=lambda p: -float(vec[p] @ qv))[:50]) | set(top20))
                answers = {j: str(hops[j]["answer"]) for j in range(len(hops))}
                sub = fill(h["question"], answers)
                texts = {f: [] for f in forms}
                facts = filtered.get(s["id"], [])
                shared = "\nRelated facts: " + "; ".join(" ".join(t) for t in facts[:3]) if facts else ""
                for p in cand:
                    low = idx.low[p]
                    linked = [" ".join(t) for t in facts if t[0].lower() in low or t[2].lower() in low][:3]
                    q_real, q_rand, q_neut = padded(idx, all_triples, q, linked, f"{s['id']}-{i}-{p}")
                    sub_real, sub_rand, sub_neut = padded(idx, all_triples, sub, idx.facts(p, [bridge]), f"{s['id']}-{i}-{p}")
                    row_text = {"q": q, "q_entity": f"{q} ({hops[k]['answer']})", "sub_placeholder": fill(h["question"], {j: a for j, a in answers.items() if j != k}), "sub_filled": sub,
                                "q_facts": q_real, "q_facts_shared": q + shared, "q_random": q_rand, "q_neutral": q_neut, "sub_facts": sub_real, "sub_random": sub_rand, "sub_neutral": sub_neut}
                    for f in forms:
                        texts[f].append(row_text[f])
                row = {"id": s["id"], "hop": i, "reach": gid[i] in cand, "n_cand": len(cand)}
                for f in forms:
                    sc = dict(zip(cand, mdl.ce(list(zip(texts[f], (idx.text[p] for p in cand))))))
                    row[f] = 1 + sum(v > sc[gid[i]] for v in sc.values()) if gid[i] in sc else None
                rows.append(row)
        print(f"  links {len(rows)} CE pairs {mdl.pairs}", flush=True)
    reach = [r for r in rows if r["reach"]]
    summary = {"links": len(rows), "reachable": len(reach)}
    for f in forms:
        summary[f] = {"hit1": 100 * np.mean([r[f] == 1 for r in reach]), "hit5": 100 * np.mean([r[f] <= 5 for r in reach]), "mrr": float(np.mean([1 / r[f] for r in reach]))}
        print(f"P0X {f}: hit@1 {summary[f]['hit1']:.1f} hit@5 {summary[f]['hit5']:.1f} MRR {summary[f]['mrr']:.3f} (reachable {len(reach)}/{len(rows)})", flush=True)
    for a, b in (("q", "q_entity"), ("q", "sub_placeholder"), ("sub_placeholder", "sub_filled"), ("q_entity", "sub_filled"), ("q", "q_facts"), ("q", "q_facts_shared"), ("q", "q_random"), ("q", "q_neutral"),
                 ("q_facts", "q_random"), ("sub_filled", "sub_facts"), ("sub_filled", "sub_random"), ("sub_filled", "sub_neutral"), ("sub_random", "sub_facts"), ("sub_neutral", "sub_random")):
        d, p = paired_bootstrap([float(r[b] == 1) - float(r[a] == 1) for r in reach])
        summary[f"{a}->{b}"] = {"delta": 100 * d, "p": p}
        print(f"P0X {a} -> {b}: hit@1 {100 * d:+.1f} (p={p:.4f})", flush=True)
    if not args.limit:
        dump({"summary": summary, "rows": rows}, ROOT / "outputs/musique/bridgelook_p0x_dev.json")
    return GO


def p0y(args):
    """Gate 1, fixed before the run: the triple x bridge-state interaction with one triple source for both rows.
    shared = the question's filtered facts, one string for every candidate; own = each candidate's triples that mention the bridge."""
    ds = args.dataset
    idx, mdl = Index(ds), Models()
    vec = mdl.passage_vectors(idx)
    samples, queries = mech_samples(ds, args.limit, args.part)
    filtered = {i: [" ".join(t) for t in facts][:3] for i, facts in luna_facts(ds, args.part).items()}
    all_triples = [i for i, t in enumerate(idx.triples) if t]
    forms = ["q", "sub", "q_shared", "sub_shared", "q_shared_random", "sub_shared_random", "q_own", "sub_own", "q_own_random", "sub_own_random"]
    rows = []
    for s, q in zip(samples, queries):
        hops = s["question_decomposition"]
        gid = [idx.id_of_text.get(s["paragraphs"][h["paragraph_support_idx"]]["title"] + "\n" + s["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]) for h in hops]
        qv = mdl.query(q)
        top20 = np.argsort(-(vec @ qv))[:20].tolist()
        for i, h in enumerate(hops):
            for k in refs(h["question"]):
                if not 0 <= k < i or gid[i] is None:
                    continue
                bridge = str(hops[k]["answer"]).lower()
                cand = sorted(set(sorted(idx.with_value(bridge), key=lambda p: -float(vec[p] @ qv))[:50]) | set(top20))
                sub = fill(h["question"], {j: str(hops[j]["answer"]) for j in range(len(hops))})
                q_sh, q_sh_r, _ = padded(idx, all_triples, q, filtered.get(s["id"], []), f"{s['id']}-{i}")
                sub_sh, sub_sh_r, _ = padded(idx, all_triples, sub, filtered.get(s["id"], []), f"{s['id']}-{i}")
                texts = {"q": [q] * len(cand), "sub": [sub] * len(cand), "q_shared": [q_sh] * len(cand), "sub_shared": [sub_sh] * len(cand),
                         "q_shared_random": [q_sh_r] * len(cand), "sub_shared_random": [sub_sh_r] * len(cand), "q_own": [], "sub_own": [], "q_own_random": [], "sub_own_random": []}
                for p in cand:
                    own = idx.facts(p, [bridge])
                    real, rand, _ = padded(idx, all_triples, q, own, f"{s['id']}-{i}-{p}")
                    texts["q_own"].append(real)
                    texts["q_own_random"].append(rand)
                    real, rand, _ = padded(idx, all_triples, sub, own, f"{s['id']}-{i}-{p}")
                    texts["sub_own"].append(real)
                    texts["sub_own_random"].append(rand)
                row = {"id": s["id"], "hop": i, "reach": gid[i] in cand, "n_cand": len(cand), "shared_facts": len(filtered.get(s["id"], [])), "gold": gid[i], "prev_gold": gid[k],
                       "gold_has_own": bool(gid[i] in cand and idx.facts(gid[i], [bridge]))}
                for f in forms:
                    sc = dict(zip(cand, mdl.ce(list(zip(texts[f], (idx.text[p] for p in cand))))))
                    top = max(sc, key=sc.get)
                    row[f] = 1 + sum(v > sc[gid[i]] for v in sc.values()) if gid[i] in sc else None
                    row[f + "_top"] = {"pid": top, "score": sc[top], "gold_score": sc.get(gid[i]), "top_has_own": bool(idx.facts(top, [bridge]))}
                rows.append(row)
        print(f"  links {len(rows)} CE pairs {mdl.pairs}", flush=True)
    reach = [r for r in rows if r["reach"]]
    ids = [r["id"] for r in reach]
    hit = {f: 100.0 * np.array([r[f] == 1 for r in reach], dtype=float) for f in forms}
    summary = {"links": len(rows), "reachable": len(reach), "questions": len(set(ids)), "no_shared_facts": sum(r["shared_facts"] == 0 for r in reach)}
    for f in forms:
        summary[f] = cluster_ci(hit[f], ids)
        print(f"P0Y {f}: hit@1 {summary[f][0]:.1f} [{summary[f][1]:.1f}, {summary[f][2]:.1f}]", flush=True)
    contrasts = {"shared_effect_q": hit["q_shared"] - hit["q"], "shared_effect_sub": hit["sub_shared"] - hit["sub"], "interaction_shared": (hit["sub_shared"] - hit["sub"]) - (hit["q_shared"] - hit["q"]),
                 "random_minus_real_sub_shared": hit["sub_shared_random"] - hit["sub_shared"], "random_minus_real_q_shared": hit["q_shared_random"] - hit["q_shared"],
                 "own_effect_q": hit["q_own"] - hit["q"], "own_effect_sub": hit["sub_own"] - hit["sub"], "interaction_own": (hit["sub_own"] - hit["sub"]) - (hit["q_own"] - hit["q"]),
                 "random_minus_real_sub_own": hit["sub_own_random"] - hit["sub_own"], "random_minus_real_q_own": hit["q_own_random"] - hit["q_own"]}
    for name, v in contrasts.items():
        summary[name] = cluster_ci(v, ids)
        print(f"P0Y {name}: {summary[name][0]:+.1f} [{summary[name][1]:+.1f}, {summary[name][2]:+.1f}]", flush=True)
    # who takes rank 1 on the links that sub_own loses?
    lost = [r for r in reach if r["sub"] == 1 and r["sub_own"] != 1]
    won = sum(r["sub"] != 1 and r["sub_own"] == 1 for r in reach)
    audit = {"lost": len(lost), "won": won, "new_top_is_prev_hop_gold": sum(r["sub_own_top"]["pid"] == r["prev_gold"] for r in lost), "new_top_has_own_facts": sum(r["sub_own_top"]["top_has_own"] for r in lost),
             "gold_has_own_facts": sum(r["gold_has_own"] for r in lost), "median_gold_score_change": float(np.median([r["sub_own_top"]["gold_score"] - r["sub_top"]["gold_score"] for r in lost])) if lost else None,
             "median_new_top_score": float(np.median([r["sub_own_top"]["score"] for r in lost])) if lost else None, "median_gold_score_after": float(np.median([r["sub_own_top"]["gold_score"] for r in lost])) if lost else None}
    summary["audit_sub_own"] = audit
    print("P0Y audit of links lost by sub_own:", audit, flush=True)
    a, b = summary["interaction_shared"], summary["random_minus_real_sub_shared"]
    gate_a, gate_b = a[0] <= -10 and a[2] < 0, b[0] >= 5 and b[1] > 0
    summary["gate"] = {"a_interaction_same_source": gate_a, "b_harm_vs_random": gate_b, "pass": gate_a and gate_b}
    print(f"P0Y GATE 1: interaction {'pass' if gate_a else 'FAIL'}; harm vs random {'pass' if gate_b else 'FAIL'}; decision {'PASS' if gate_a and gate_b else 'FAIL'}", flush=True)
    if not args.limit:
        dump({"summary": summary, "rows": rows}, ROOT / f"outputs/{ds}/bridgelook_p0y_{mech_part(ds, args.part)}{CE_TAG}.json")
    return GO if gate_a and gate_b else STOP


def p0z(args):
    """Gate 2, fixed before the run: interventions on the triples appended to the CE query. See p0y for shared and own."""
    ds = args.dataset
    idx, mdl = Index(ds), Models()
    vec = mdl.passage_vectors(idx)
    samples, queries = mech_samples(ds, args.limit, args.part)
    filtered = {i: facts[:3] for i, facts in luna_facts(ds, args.part).items()}
    plain = lambda ts: "; ".join(" ".join(t) for t in ts)
    noent = lambda ts: "; ".join(f"X {t[1]} Y" for t in ts)
    nopred = lambda ts: "; ".join(f"{t[0]} {t[2]}" for t in ts)
    tail = lambda base, facts: base + "\nRelated facts: " + facts if facts else base
    head = lambda base, facts: "Related facts: " + facts + "\n" + base if facts else base

    def own(p, bridge):
        return [t for t in idx.triples[p] if bridge in t[0].lower() or bridge in t[2].lower()][:3]

    def about(p, bridge):  # triples of one gold passage: those naming the bridge, else its first ones
        return own(p, bridge) or idx.triples[p][:3]

    forms = ["q", "sub", "q_shared", "sub_shared", "sub_own", "q_nextgold", "sub_nextgold", "q_prev", "sub_prev", "q_shared_noent", "q_shared_nopred", "sub_shared_noent", "sub_shared_nopred",
             "sub_own_noent", "sub_own_nopred", "sub_shared_prefix", "sub_own_prefix", "sub_shared_doc", "sub_own_doc"]
    rows = []
    for s, q in zip(samples, queries):
        hops = s["question_decomposition"]
        gid = [idx.id_of_text.get(s["paragraphs"][h["paragraph_support_idx"]]["title"] + "\n" + s["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]) for h in hops]
        qv = mdl.query(q)
        top20 = np.argsort(-(vec @ qv))[:20].tolist()
        shared = filtered.get(s["id"], [])
        for i, h in enumerate(hops):
            for k in refs(h["question"]):
                if not 0 <= k < i or gid[i] is None:
                    continue
                bridge = str(hops[k]["answer"]).lower()
                cand = sorted(set(sorted(idx.with_value(bridge), key=lambda p: -float(vec[p] @ qv))[:50]) | set(top20))
                sub = fill(h["question"], {j: str(hops[j]["answer"]) for j in range(len(hops))})
                nxt, prv = plain(about(gid[i], bridge)), plain(about(gid[k], bridge)) if gid[k] is not None else ""
                same = {"q": q, "sub": sub, "q_shared": tail(q, plain(shared)), "sub_shared": tail(sub, plain(shared)), "q_nextgold": tail(q, nxt), "sub_nextgold": tail(sub, nxt), "q_prev": tail(q, prv), "sub_prev": tail(sub, prv),
                        "q_shared_noent": tail(q, noent(shared)), "q_shared_nopred": tail(q, nopred(shared)), "sub_shared_noent": tail(sub, noent(shared)), "sub_shared_nopred": tail(sub, nopred(shared)), "sub_shared_prefix": head(sub, plain(shared))}
                pairs = {f: [(t, idx.text[p]) for p in cand] for f, t in same.items()}
                ow = {p: own(p, bridge) for p in cand}
                pairs["sub_own"] = [(tail(sub, plain(ow[p])), idx.text[p]) for p in cand]
                pairs["sub_own_noent"] = [(tail(sub, noent(ow[p])), idx.text[p]) for p in cand]
                pairs["sub_own_nopred"] = [(tail(sub, nopred(ow[p])), idx.text[p]) for p in cand]
                pairs["sub_own_prefix"] = [(head(sub, plain(ow[p])), idx.text[p]) for p in cand]
                pairs["sub_own_doc"] = [(sub, tail(idx.text[p], plain(ow[p]))) for p in cand]
                pairs["sub_shared_doc"] = [(sub, tail(idx.text[p], plain(shared))) for p in cand]
                row = {"id": s["id"], "hop": i, "reach": gid[i] in cand, "gold": gid[i], "prev_gold": gid[k]}
                for f in forms:
                    sc = dict(zip(cand, mdl.ce(pairs[f])))
                    top = max(sc, key=sc.get)
                    row[f] = 1 + sum(v > sc[gid[i]] for v in sc.values()) if gid[i] in sc else None
                    row[f + "_top"] = top
                rows.append(row)
        print(f"  links {len(rows)} CE pairs {mdl.pairs}", flush=True)
    reach = [r for r in rows if r["reach"]]
    ids = [r["id"] for r in reach]
    hit = {f: 100.0 * np.array([r[f] == 1 for r in reach], dtype=float) for f in forms}
    summary = {"links": len(rows), "reachable": len(reach), "questions": len(set(ids))}
    for f in forms:
        summary[f] = cluster_ci(hit[f], ids)
        back = 100 * np.mean([r[f + "_top"] == r["prev_gold"] for r in reach])
        summary[f + "_top_is_prev_gold"] = back
        print(f"P0Z {f}: hit@1 {summary[f][0]:.1f} [{summary[f][1]:.1f}, {summary[f][2]:.1f}]; rank 1 is the previous hop's gold {back:.1f}%", flush=True)
    contrasts = {"nextgold_vs_sub": hit["sub_nextgold"] - hit["sub"], "nextgold_vs_q": hit["q_nextgold"] - hit["q"], "prev_vs_sub": hit["sub_prev"] - hit["sub"], "prev_vs_q": hit["q_prev"] - hit["q"],
                 "shared_noent_vs_nopred": hit["sub_shared_noent"] - hit["sub_shared_nopred"], "own_noent_vs_nopred": hit["sub_own_noent"] - hit["sub_own_nopred"], "q_noent_vs_nopred": hit["q_shared_noent"] - hit["q_shared_nopred"],
                 "shared_noent_vs_sub": hit["sub_shared_noent"] - hit["sub"], "shared_nopred_vs_sub": hit["sub_shared_nopred"] - hit["sub"], "own_noent_vs_sub": hit["sub_own_noent"] - hit["sub"], "own_nopred_vs_sub": hit["sub_own_nopred"] - hit["sub"],
                 "shared_prefix_vs_suffix": hit["sub_shared_prefix"] - hit["sub_shared"], "shared_doc_vs_suffix": hit["sub_shared_doc"] - hit["sub_shared"], "own_prefix_vs_suffix": hit["sub_own_prefix"] - hit["sub_own"], "own_doc_vs_suffix": hit["sub_own_doc"] - hit["sub_own"]}
    for name, v in contrasts.items():
        summary[name] = cluster_ci(v, ids)
        print(f"P0Z {name}: {summary[name][0]:+.1f} [{summary[name][1]:+.1f}, {summary[name][2]:+.1f}]", flush=True)
    pos = summary["nextgold_vs_sub"]
    apart = lambda c: abs(c[0]) >= 10 and (c[1] > 0 or c[2] < 0)
    gate_a, gate_b = pos[0] > 0 and pos[1] > 0, apart(summary["shared_noent_vs_nopred"]) or apart(summary["own_noent_vs_nopred"])
    summary["gate"] = {"a_positive_control": gate_a, "b_masks_separate": gate_b, "pass": gate_a and gate_b}
    print(f"P0Z GATE 2: positive control {'pass' if gate_a else 'FAIL'}; masks separate {'pass' if gate_b else 'FAIL'}; decision {'PASS' if gate_a and gate_b else 'FAIL'}", flush=True)
    if not args.limit:
        dump({"summary": summary, "rows": rows}, ROOT / f"outputs/{ds}/bridgelook_p0z_{mech_part(ds, args.part)}{CE_TAG}.json")
    return GO if gate_a and gate_b else STOP


def p0w(args):
    """Gate 3, fixed before the run: does the interaction survive when the bridge comes from the reader, or is wrong?"""
    ds = args.dataset
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    samples, queries = mech_samples(ds, args.limit, args.part)
    filtered = {i: [" ".join(t) for t in facts][:3] for i, facts in luna_facts(ds, args.part).items()}
    all_triples = [i for i, t in enumerate(idx.triples) if t]
    full = ["q", "q_shared", "sub", "sub_shared", "sub_shared_random", "sub_own", "sub_own_random", "sub_shared_doc", "sub_own_doc", "sub_prev", "q_own", "q_own_doc", "q_shared_doc"]
    wanted = {"gold": full, "pred": [f for f in full if f not in ("q_own", "q_own_doc", "q_shared_doc")], "wrong": ["q", "q_shared", "sub", "sub_shared", "sub_shared_random", "sub_own", "sub_own_random"]}
    tail = lambda base, facts: base + "\nRelated facts: " + "; ".join(facts) if facts else base
    shape = lambda a: any(c.isdigit() for c in a)
    pool = [str(s["question_decomposition"][k]["answer"]) for s, k, _, _ in links(samples, idx)]
    rng, cache, rows = random.Random(0), {}, []
    for s, q in zip(samples, queries):
        hops = s["question_decomposition"]
        gid = [idx.id_of_text.get(s["paragraphs"][h["paragraph_support_idx"]]["title"] + "\n" + s["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]) for h in hops]
        qv = mdl.query(q)
        top20 = np.argsort(-(vec @ qv))[:20].tolist()
        shared = filtered.get(s["id"], [])
        for i, h in enumerate(hops):
            for k in refs(h["question"]):
                if not 0 <= k < i or gid[i] is None:
                    continue
                gold = str(hops[k]["answer"])
                top, spans = bridge_spans(idx, mdl, reader, vec, hops, k, cache)
                pred = snap(idx, spans[0][0], top[spans[0][2]]) if spans else gold  # shortcut: no span keeps the gold bridge, rare, counted in the summary
                wrong = rng.choice([a for a in pool if shape(a) == shape(gold) and not same(a, gold)] or pool)
                row = {"id": s["id"], "hop": i, "gold_bridge": gold, "pred": pred, "wrong": wrong, "pred_correct": same(pred, gold), "no_span": not spans}
                answers = {j: str(hops[j]["answer"]) for j in range(len(hops))}
                for name, b in (("gold", gold), ("pred", pred), ("wrong", wrong)):
                    low = b.lower()
                    cand = sorted(set(sorted(idx.with_value(low), key=lambda p: -float(vec[p] @ qv))[:50]) | set(top20))
                    sub = fill(h["question"], {**answers, k: b})
                    _, sub_sh_r, _ = padded(idx, all_triples, sub, shared, f"{s['id']}-{i}")
                    prv = (idx.facts(gid[k], [low]) or [" ".join(t) for t in idx.triples[gid[k]][:3]]) if gid[k] is not None else []
                    own = {p: idx.facts(p, [low]) for p in cand}
                    rand = {p: padded(idx, all_triples, sub, own[p], f"{s['id']}-{i}-{p}-{name}")[1] for p in cand}
                    make = {"q": lambda p: (q, idx.text[p]), "q_shared": lambda p: (tail(q, shared), idx.text[p]), "sub": lambda p: (sub, idx.text[p]), "sub_shared": lambda p: (tail(sub, shared), idx.text[p]),
                            "sub_shared_random": lambda p: (sub_sh_r, idx.text[p]), "sub_own": lambda p: (tail(sub, own[p]), idx.text[p]), "sub_own_random": lambda p: (rand[p], idx.text[p]),
                            "sub_shared_doc": lambda p: (sub, tail(idx.text[p], shared)), "sub_own_doc": lambda p: (sub, tail(idx.text[p], own[p])), "sub_prev": lambda p: (tail(sub, prv), idx.text[p]),
                            "q_own": lambda p: (tail(q, own[p]), idx.text[p]), "q_own_doc": lambda p: (q, tail(idx.text[p], own[p])), "q_shared_doc": lambda p: (q, tail(idx.text[p], shared))}
                    for f in wanted[name]:
                        sc = dict(zip(cand, mdl.ce([make[f](p) for p in cand])))
                        row[f"{name}_{f}"] = max(sc, key=sc.get) == gid[i]  # a gold passage outside the candidates is a miss: wrong bridges really lose it
                rows.append(row)
        print(f"  links {len(rows)} CE pairs {mdl.pairs}", flush=True)
    ids = [r["id"] for r in rows]
    summary = {"links": len(rows), "questions": len(set(ids)), "pred_correct": 100 * np.mean([r["pred_correct"] for r in rows]), "no_span": sum(r["no_span"] for r in rows)}
    hit = lambda key, sub_rows=rows: 100.0 * np.array([r[key] for r in sub_rows], dtype=float)

    def contrasts(name, sub_rows, tag=""):
        gi = [r["id"] for r in sub_rows]
        h = lambda f: hit(f"{name}_{f}", sub_rows)
        out = {f: cluster_ci(h(f), gi) for f in wanted[name]}
        out["interaction_shared"] = cluster_ci((h("sub_shared") - h("sub")) - (h("q_shared") - h("q")), gi)
        out["harm_vs_random_shared"] = cluster_ci(h("sub_shared_random") - h("sub_shared"), gi)
        out["harm_vs_random_own"] = cluster_ci(h("sub_own_random") - h("sub_own"), gi)
        for f, c in out.items():
            print(f"P0W {name}{tag} {f}: {c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]" if f.startswith(("interaction", "harm")) else f"P0W {name}{tag} {f}: hit@1 {c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]", flush=True)
        return out

    for name in wanted:
        summary[name] = contrasts(name, rows)
    summary["pred_when_correct"] = contrasts("pred", [r for r in rows if r["pred_correct"]], " (reader correct)")
    summary["pred_when_wrong"] = contrasts("pred", [r for r in rows if not r["pred_correct"]], " (reader wrong)")
    print(f"P0W reader correct on {summary['pred_correct']:.1f}% of {len(rows)} links; no span on {summary['no_span']}", flush=True)
    g, p = summary["gold"], summary["pred"]
    ia, ha = p["interaction_shared"], p["harm_vs_random_shared"]
    gate_a = ia[0] < 0 and ia[2] < 0 and abs(ia[0]) >= 0.5 * abs(g["interaction_shared"][0])
    gate_b = ha[0] > 0 and ha[1] > 0 and ha[0] >= 0.5 * g["harm_vs_random_shared"][0]
    summary["gate"] = {"a_interaction_predicted": gate_a, "b_harm_predicted": gate_b, "pass": gate_a and gate_b}
    print(f"P0W GATE 3: interaction {'pass' if gate_a else 'FAIL'}; harm vs random {'pass' if gate_b else 'FAIL'}; decision {'PASS' if gate_a and gate_b else 'FAIL'}", flush=True)
    if not args.limit:
        dump({"summary": summary, "rows": rows}, ROOT / f"outputs/{ds}/bridgelook_p0w_{mech_part(ds, args.part)}{CE_TAG}.json")
    return GO if gate_a and gate_b else STOP


def confirm(args):
    """Gate 7, fixed before the run: p0y on MuSiQue test for the five rerankers, 99% cluster CIs (Bonferroni over 5)."""
    tags = {"v2m3": "BGE", "large": "BGE", "minilm": "MiniLM", "jina": "Jina", "monot5": "T5"}
    res, fams = {}, set()
    for tag, fam in tags.items():
        rows = [r for r in json.load(open(ROOT / f"outputs/musique/bridgelook_p0y_test_{tag}.json"))["rows"] if r["reach"]]
        ids = [r["id"] for r in rows]
        hit = lambda f: 100.0 * np.array([r[f] == 1 for r in rows], dtype=float)
        inter = cluster_ci((hit("sub_shared") - hit("sub")) - (hit("q_shared") - hit("q")), ids, level=99)
        harm = cluster_ci(hit("sub_shared_random") - hit("sub_shared"), ids, level=99)
        res[tag] = {"links": len(rows), "questions": len(set(ids)), "interaction_shared_99": inter, "harm_vs_random_shared_99": harm,
                    **{f: float(hit(f).mean()) for f in ("q", "sub", "q_shared", "sub_shared", "sub_shared_random", "sub_own", "sub_own_random")}}
        ok = inter[0] <= -10 and inter[2] < 0
        if ok and fam != "BGE":
            fams.add(fam)
        print(f"CONFIRM {tag}: links {len(rows)}; interaction {inter[0]:+.1f} [{inter[1]:+.1f}, {inter[2]:+.1f}]; harm vs random {harm[0]:+.1f} [{harm[1]:+.1f}, {harm[2]:+.1f}]; "
              f"hit@1 q {res[tag]['q']:.1f} sub {res[tag]['sub']:.1f} q_shared {res[tag]['q_shared']:.1f} sub_shared {res[tag]['sub_shared']:.1f}", flush=True)
    v = res["v2m3"]
    gate_a = v["interaction_shared_99"][0] <= -10 and v["interaction_shared_99"][2] < 0 and v["harm_vs_random_shared_99"][0] >= 5 and v["harm_vs_random_shared_99"][1] > 0
    gate_b = len(fams) >= 2
    res["gate"] = {"a_v2m3": gate_a, "b_families": sorted(fams), "pass": gate_a and gate_b}
    print(f"CONFIRM GATE 7: bge-v2-m3 {'pass' if gate_a else 'FAIL'}; families outside BGE {sorted(fams)}; decision {'PASS' if gate_a and gate_b else 'FAIL'}", flush=True)
    dump(res, ROOT / "outputs/musique/bridgelook_confirm_test.json")
    return GO if gate_a and gate_b else STOP


# ---------------------------------------------------------------- #1 routing

def is_chain(hops):
    return bool(hops) and any(refs(h) for h in hops)


RULES = {"chain": lambda hops, m: is_chain(hops), "conf": lambda hops, m: m is not None and m >= TAU,
         "chain_conf": lambda hops, m: is_chain(hops) and m is not None and m >= TAU, "deep": lambda hops, m: bool(hops) and len(hops) >= 3}


def route(args):
    """Bridge branch alone when a rule fires, the frozen merge otherwise. Rules only read the skeleton and the reader score, both known at query time."""
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    samples, _, gold_docs, _ = load(ds, args.part)
    samples, gold_docs = samples[:args.limit], gold_docs[:args.limit]
    d1 = json.load(open(out_dir / f"bridgelook_d1_{args.part}.json"))
    ids = [s["id"] for s in samples]
    choice = None
    if args.part != "dev":
        choice = json.load(open(ROOT / "outputs/bridgelook_route_choice.json"))["rule"]
        if choice is None:
            print("no rule passed on dev, nothing to run on", args.part)
            return GO
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    path = out_dir / f"bridgelook_route_{args.part}.json"
    saved = json.load(open(path)) if path.exists() and not args.limit else {}
    if not saved:
        b, m = bridge_branch(idx, mdl, reader, vec, samples, d1["A_new"], d1["hops"])
        saved = {"blists": b, "margins": m}
        if not args.limit:
            dump(saved, path)
    b, m = saved["blists"], saved["margins"]
    frozen = {i: merge_lists(d1["A_new"][i], b[i], None, 0, False) for i in ids}
    ref = ranks_of(idx, samples, gold_docs, frozen)
    res = {"alone": report(ds, "ROUTE alone vs frozen", ranks_of(idx, samples, gold_docs, b), ref, ids)}
    top5 = {"frozen": {i: frozen[i][:5] for i in ids}, "alone": {i: b[i][:5] for i in ids}, "base": {i: d1["A_old"][i][:5] for i in ids}}
    for name, rule in RULES.items():
        if choice and name != choice:
            continue
        lists = {i: b[i] if b[i] and rule(d1["hops"].get(i), m[i]) else frozen[i] for i in ids}
        res[name] = report(ds, f"ROUTE {name} vs frozen (fires on {100 * np.mean([lists[i] is b[i] for i in ids]):.0f}%)", ranks_of(idx, samples, gold_docs, lists), ref, ids)
        top5[name] = {i: lists[i][:5] for i in ids}
    if not args.limit:
        dump(res, out_dir / f"bridgelook_route_summary_{args.part}.json")
        dump(top5, out_dir / f"bridgelook_route_top5_{args.part}.json")
    return GO


def choose(args):
    """Gate, fixed before the run, on dev: MuSiQue and 2Wiki full@5 >= +2 with R@5 >= -0.5; HotpotQA R@5 and full@5 >= -0.5. Largest mean full@5 gain wins."""
    res = {ds: json.load(open(ROOT / f"outputs/{ds}/bridgelook_route_summary_dev.json")) for ds in SHORT}
    passing = {}
    for name in RULES:
        mu, wi, ho = (res[ds][name]["all"] for ds in SHORT)
        ok = all(x["full_delta"] >= 2 and x["delta"] >= -0.5 for x in (mu, wi)) and ho["delta"] >= -0.5 and ho["full_delta"] >= -0.5
        print(f"CHOOSE {name}: pass={ok} full@5 {mu['full_delta']:+.1f} / {wi['full_delta']:+.1f} / {ho['full_delta']:+.1f}; R@5 {mu['delta']:+.1f} / {wi['delta']:+.1f} / {ho['delta']:+.1f}", flush=True)
        if ok:
            passing[name] = np.mean([x["full_delta"] for x in (mu, wi, ho)])
    rule = max(passing, key=passing.get) if passing else None
    print("CHOOSE rule:", rule)
    dump({"rule": rule}, ROOT / "outputs/bridgelook_route_choice.json")
    return GO


# ---------------------------------------------------------------- shared with the paid steps

def open_rag(ds, part, llm):
    legacy = ["--adopt_legacy_openie", "true"] if ds == "musique" else []
    sys.argv = [sys.argv[0], "--dataset", ds, *legacy, "--qa_llm_name", llm, "--qa_llm_base_url", BASE_URL, "--qa_llm_api_key_env", "DEPLOY_API_KEY", "--qa_max_new_tokens", "8192", "--part", part]
    rargs = runner.parse_args()
    save_dir, docs, samples, queries, gold_docs, gold_answers = runner.load_dataset(rargs)
    return rargs, runner.build_config(rargs, save_dir), docs, samples, queries, gold_docs, gold_answers


# ---------------------------------------------------------------- #5 separate planner call

PLANNER = ("Decompose the question into single-hop sub-questions, in the order they must be answered; refer to the answer of sub-question k as #k. "
           "Output the field `[[ ## hops ## ]]` with a JSON list of strings, e.g. [\"Who directed the film Titanic?\", \"Who is the spouse of #1?\"], "
           "and then end with the marker for `[[ ## completed ## ]]`.")


def split(args):
    """The skeleton comes from its own LLM call, branch A from the old filter prompt: 3 calls per question instead of 2. Compared with the frozen merged call."""
    from src.hipporag.HippoRAG import HippoRAG
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    rargs, config, docs, samples, queries, gold_docs, _ = open_rag(ds, args.part, DEEPSEEK)
    samples, queries, gold_docs = samples[:args.limit], queries[:args.limit], gold_docs[:args.limit]
    path = out_dir / f"bridgelook_split_{args.part}.json"
    saved = json.load(open(path)) if path.exists() and not args.limit else {}
    if "hops" not in saved:
        with HippoRAG(global_config=config) as rag:
            rag.index(docs)
            runner.setup_online(rag, rargs, config)
            infer, kw = rag.rerank_filter.llm_infer_fn, rag.rerank_filter.default_gen_kwargs
            usage = {"in": 0, "out": 0, "calls": 0, "empty": 0}

            def plan(q):
                reply, meta, cached = infer(messages=[{"role": "user", "content": f"[[ ## question ## ]]\n{q}\n\n{PLANNER}"}], **kw)
                if not cached:
                    usage["calls"] += 1
                    usage["in"] += meta.get("prompt_tokens", 0)
                    usage["out"] += meta.get("completion_tokens", 0)
                usage["empty"] += not reply
                return parse_hops(reply)

            with ThreadPoolExecutor(4) as pool:
                hops = list(pool.map(plan, queries))
        if np.mean([not h for h in hops]) > 0.3:  # a gateway outage returns empty replies, do not record them as results
            sys.exit(f"SPLIT {ds} {args.part}: too many missing skeletons, not saved (usage {usage})")
        saved = {"hops": {s["id"]: h for s, h in zip(samples, hops)}, "usage": usage}
        if not args.limit:
            dump(saved, path)
    d1 = json.load(open(out_dir / f"bridgelook_d1_{args.part}.json"))
    ids = [s["id"] for s in samples]
    print(f"SPLIT {SHORT[ds]} {args.part}: usage {saved['usage']}; missing skeleton {100 * np.mean([not saved['hops'].get(i) for i in ids]):.1f}% vs merged {100 * np.mean([not d1['hops'].get(i) for i in ids]):.1f}%", flush=True)
    if ds == "musique":
        struct = lambda hs: [tuple(sorted(refs(h))) for h in hs]
        deep = [s for s in samples if s["id"].startswith(("3hop", "4hop"))]
        acc = lambda H: 100 * np.mean([bool(H.get(s["id"])) and struct(H[s["id"]]) == struct([h["question"] for h in s["question_decomposition"]]) for s in deep])
        print(f"SPLIT structure correct on 3+4-hop: separate {acc(saved['hops']):.1f}% vs merged {acc(d1['hops']):.1f}%", flush=True)
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    if "blists" not in saved:
        saved["blists"] = bridge_branch(idx, mdl, reader, vec, samples, d1["A_old"], saved["hops"])[0]
        if not args.limit:
            dump(saved, path)
    b = saved["blists"]
    new = ranks_of(idx, samples, gold_docs, {i: merge_lists(d1["A_old"][i], b[i], None, 0, False) for i in ids})
    a_old = ranks_of(idx, samples, gold_docs, d1["A_old"])
    res = {"vs_A": report(ds, f"SPLIT {args.part} separate call vs A", new, a_old, ids)}
    ref_path = out_dir / ("bridgelook_abl_test.json" if args.part == "test" else "bridgelook_route_dev.json")
    if ref_path.exists():
        data = json.load(open(ref_path))
        fb = data.get("full") or data.get("blists")
        ref = ranks_of(idx, samples, gold_docs, {i: merge_lists(d1["A_new"][i], fb[i], None, 0, False) for i in ids})
        res["vs_merged"] = report(ds, f"SPLIT {args.part} separate call vs merged call", new, ref, ids)
    if not args.limit:
        dump(res, out_dir / f"bridgelook_split_summary_{args.part}.json")
    return GO


# ---------------------------------------------------------------- #4 EM/F1 of saved lists

def read2(args):
    """The reader reads saved top-5 lists on test (DeepSeek skeletons, 4 threads, original QA prompt); finished lists are kept. Pairs are compared with the frozen list."""
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.evaluation.qa_eval import QAExactMatch, QAF1Score
    from src.hipporag.utils.misc_utils import QuerySolution
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    rargs, config, docs, samples, queries, _, gold_answers = open_rag(ds, "test", LLMS[args.llm])
    samples, queries, gold_answers = samples[:args.limit], queries[:args.limit], gold_answers[:args.limit]
    ids = [s["id"] for s in samples]
    d1 = json.load(open(out_dir / "bridgelook_d1_test.json"))
    full = json.load(open(out_dir / "bridgelook_abl_test.json"))["full"]
    lists = {"frozen": {i: merge_lists(d1["A_new"][i], full[i], None, 0, False)[:5] for i in ids}, "alone": {i: full[i][:5] for i in ids}, "A": {i: d1["A_old"][i][:5] for i in ids}}
    rp = out_dir / "bridgelook_route_top5_test.json"
    if rp.exists():
        lists.update({k: v for k, v in json.load(open(rp)).items() if k not in ("frozen", "alone", "base")})
    path = out_dir / f"bridgelook_read2_test_{args.llm}.json"
    rows = json.load(open(path)) if path.exists() and not args.limit else {}
    idx = Index(ds)
    with HippoRAG(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, rargs, config)
        for name in args.lists.split(","):
            if name in rows or name not in lists:
                continue
            sols = [QuerySolution(question=q, docs=[idx.text[p] for p in lists[name][i]]) for i, q in zip(ids, queries)]
            with ThreadPoolExecutor(4) as pool:
                done = [r[0] for r in pool.map(rag.qa, [sols[k::4] for k in range(4)])]  # qa() returns new solutions, it does not fill its input
            answers = [""] * len(sols)
            for k, chunk in enumerate(done):
                for j, sol in enumerate(chunk):
                    answers[k + 4 * j] = sol.answer or ""
            if np.mean([not a.strip() for a in answers]) > 0.3:  # a gateway outage returns empty answers, do not record them as results
                sys.exit(f"READ2 {ds} {args.llm} {name}: too many empty answers, not saved")
            golds = [list(g) for g in gold_answers]
            _, em = QAExactMatch().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
            _, f1 = QAF1Score().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
            rows[name] = {i: {"answer": a, "em": e["ExactMatch"], "f1": f["F1"]} for i, a, e, f in zip(ids, answers, em, f1)}
            if not args.limit:
                dump(rows, path)
    res = {}
    for name, r in rows.items():
        res[name] = {"EM": 100 * np.mean([x["em"] for x in r.values()]), "F1": 100 * np.mean([x["f1"] for x in r.values()]), "empty": 100 * np.mean([not x["answer"].strip() for x in r.values()])}
        line = f"READ2 {SHORT[ds]} {args.llm} {name}: EM {res[name]['EM']:.1f} F1 {res[name]['F1']:.1f} empty {res[name]['empty']:.1f}%"
        if name != "frozen" and "frozen" in rows:
            for m in ("em", "f1"):
                d, p = paired_bootstrap([r[i][m] - rows["frozen"][i][m] for i in r])
                res[name][f"d_{m}"], res[name][f"p_{m}"] = 100 * d, p
                line += f" | {m.upper()} vs frozen {100 * d:+.1f} (p={p:.4f})"
        print(line, flush=True)
    if not args.limit:
        dump(res, out_dir / f"bridgelook_read2_summary_test_{args.llm}.json")
    return GO


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["skel", "p0x", "p0y", "p0z", "p0w", "confirm", "route", "choose", "split", "read2"])
    parser.add_argument("--dataset", default="musique")
    parser.add_argument("--part", default="dev")
    parser.add_argument("--limit", type=int)  # smoke tests only: nothing is saved
    parser.add_argument("--llm", default="deepseek", choices=list(LLMS))
    parser.add_argument("--lists", default="frozen,alone")
    a = parser.parse_args()
    sys.exit({"skel": skel, "p0x": p0x, "p0y": p0y, "p0z": p0z, "p0w": p0w, "confirm": confirm, "route": route, "choose": choose, "split": split, "read2": read2}[a.step](a))
