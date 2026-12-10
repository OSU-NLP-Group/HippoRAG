"""SkelBind on dev: retrieval as binding the variables of a question skeleton, with the triple-augmented CE as the potential.

No seeds and no PPR: each sub-question of the skeleton gets candidates through the OpenIE entity index (+ BGE-M3), the
cross-encoder scores (sub-question with the bridge filled in + <=3 triples of the passage that contain the bridge, passage),
and the assignment of bridge entities that maximises sum_i log sigmoid(psi_i) is searched jointly. Thresholds are the ones
fixed before any number was seen. Exit code 0 = go, 3 = stop.

Usage (from HippoRAG/):
  .venv/bin/python reproduce/skelbind.py p0                  # CE with the gold bridge, four query forms ($0)
  .venv/bin/python reproduce/skelbind.py p3                  # SkelBind with gold skeletons + sequential variant ($0)
  .venv/bin/python reproduce/skelbind.py p2 [--limit 100]    # DeepSeek skeletons for MuSiQue dev (paid)
  .venv/bin/python reproduce/skelbind.py e1 --dataset musique  # SkelBind with DeepSeek skeletons (paid for 2Wiki/HotpotQA)
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main as runner  # noqa: E402
from reproduce.analyze_runs import paired_bootstrap  # noqa: E402

DEEPSEEK = "deepseek-ai/deepseek-v4.1-flash-1017"
HUB = 200  # entities in more passages than this are hubs ("united states"): no candidates through them
GO, STOP = 0, 3


class Index:
    """Passages, OpenIE entities/triples and BGE-M3 vectors of one dataset, keyed by position in the OpenIE file."""

    def __init__(self, ds):
        docs = json.load(open(ROOT / f"outputs/{ds}/openie_results_ner_gpt-4o-mini.json", encoding="utf-8"))["docs"]
        self.keys = [d["idx"] for d in docs]
        self.text = [d["passage"] for d in docs]
        self.low = [t.lower() for t in self.text]
        self.id_of_text = {t: i for i, t in enumerate(self.text)}
        self.triples = [[tuple(str(x) for x in t) for t in d["extracted_triples"] if len(t) == 3] for d in docs]
        self.ents, self.inv = [], {}
        for i, d in enumerate(docs):
            es = {str(e).lower() for e in d["extracted_entities"]} | {x.lower() for t in self.triples[i] for x in (t[0], t[2])}
            self.ents.append(es)
            for e in es:
                self.inv.setdefault(e, set()).add(i)
        self.names = [e for e in self.inv if len(e) >= 4 and len(self.inv[e]) <= HUB]
        self.ds = ds

    def with_value(self, v):
        """Passages that contain the entity v (entity index, or the string itself for values OpenIE spelled differently)."""
        hits = set(self.inv.get(v, ()))
        if len(v) >= 4:
            hits |= {i for i, t in enumerate(self.low) if v in t}
        return hits if len(hits) <= HUB else set()

    def facts(self, i, values):
        return [" ".join(t) for t in self.triples[i] if any(v in t[0].lower() or v in t[2].lower() for v in values)][:3]

    def anchors(self, text):
        """Entities named in a sub-question; a name inside a longer matched name is dropped."""
        low = text.lower()
        found = sorted((e for e in self.names if e in low), key=len, reverse=True)
        return [e for k, e in enumerate(found) if not any(e in f for f in found[:k])]


class Models:
    """bge-reranker-v2-m3 (same input format and truncation as HippoRAG.rerank_passages/link_rank) and BGE-M3, memoised."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, T5ForConditionalGeneration
        self.torch, dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        name = os.environ.get("BL_CE", "BAAI/bge-reranker-v2-m3")  # the same experiments on other zero-shot rerankers
        self.t5 = "t5" in name.lower()
        remote = "jina" in name.lower()  # read before use: its modeling code is pinned by the snapshot in the HF cache
        self.ce_tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote, use_fast=not self.t5)  # the monoT5 repo only ships spiece.model
        if self.t5:  # T5 overflows in float16
            self.ce_model = T5ForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
            self.t5_true, self.t5_false = self.ce_tok.encode("true")[0], self.ce_tok.encode("false")[0]
            self.t5_tail = self.ce_tok.encode(" Relevant:")
        else:
            self.ce_model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype, trust_remote_code=remote).to(dev).eval()
        self.emb_tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        self.emb_model = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=dtype).to(dev).eval()
        self.dev, self.memo, self.qvec, self.vectors = dev, {}, {}, {}
        self.pairs = 0

    def ce(self, pairs):
        todo = list(dict.fromkeys(p for p in pairs if p not in self.memo))
        for k in range(0, len(todo), 16):
            batch = todo[k:k + 16]
            with self.torch.no_grad():
                if self.t5:
                    self.memo.update(zip(batch, self.t5_scores(batch)))
                    continue
                x = self.ce_tok([a for a, _ in batch], [b for _, b in batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
                self.memo.update(zip(batch, self.ce_model(**x).logits.view(-1).float().cpu().numpy().tolist()))
        self.pairs += len(todo)
        return [self.memo[p] for p in pairs]

    def t5_scores(self, batch):
        """monoT5 (Nogueira et al. 2020): log-odds of "true" as the first decoder token; the document is cut so that " Relevant:" survives."""
        ids = [self.ce_tok.encode(f"Query: {a} Document: {b}", add_special_tokens=False, truncation=True, max_length=512 - len(self.t5_tail))[:512 - len(self.t5_tail)] + self.t5_tail for a, b in batch]
        x = self.ce_tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.dev)
        start = self.torch.full((len(ids), 1), self.ce_model.config.decoder_start_token_id, device=self.dev)
        logits = self.ce_model(**x, decoder_input_ids=start).logits[:, 0].float()
        return (logits[:, self.t5_true] - logits[:, self.t5_false]).cpu().numpy().tolist()

    def embed(self, texts):
        out = []
        for k in range(0, len(texts), 16):
            with self.torch.no_grad():
                x = self.emb_tok(texts[k:k + 16], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.dev)
                out.append(self.torch.nn.functional.normalize(self.emb_model(**x).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def passage_vectors(self, idx):
        """BGE-M3 passage vectors (CLS, cosine) as in HippoRAG.bge_search; reuses its cache when present."""
        if idx.ds not in self.vectors:
            own = ROOT / f"outputs/{idx.ds}/skelbind_bge_m3.npz"
            cached = [*ROOT.glob(f"outputs/{idx.ds}/*/bge_BAAI_bge-m3_passages.npz"), own]
            hit = next((np.load(c) for c in cached if c.exists()), None)
            if hit is not None and set(hit["keys"].tolist()) >= set(idx.keys):
                row = {k: r for r, k in enumerate(hit["keys"].tolist())}
                vec = hit["vectors"][[row[k] for k in idx.keys]]
            else:
                order = np.argsort([len(t) for t in idx.text])
                vec = np.zeros((len(idx.text), 1024), dtype=np.float32)
                vec[order] = self.embed([idx.text[i] for i in order])
                np.savez(own, keys=np.asarray(idx.keys), vectors=vec)
            self.vectors[idx.ds] = vec
        return self.vectors[idx.ds]

    def query(self, text):
        if text not in self.qvec:
            self.qvec[text] = self.embed([text])[0]
        return self.qvec[text]


def logsig(x):
    return -np.logaddexp(0.0, -np.asarray(x, dtype=float))


def refs(text):
    return [int(k) - 1 for k in re.findall(r"#(\d+)", text)]


def fill(text, values):
    return re.sub(r"#(\d+)", lambda m: values.get(int(m.group(1)) - 1, m.group(0)), text)


def skelbind(idx, mdl, q, hops, M, dense, beam=25):
    """Ranked passage ids for question q and skeleton hops [{'q': sub-question with #k, 'compare': bool}], best assignment first."""
    vec, qlow, scored = mdl.passage_vectors(idx), q.lower(), [{} for _ in hops]

    def expand(i, assign):
        h = hops[i]
        if h.get("compare"):
            return [(None, 0.0, None)]
        sub = fill(h["q"], assign)
        values = [assign[k] for k in refs(h["q"]) if k in assign] or idx.anchors(sub)
        fv = mdl.query(sub)
        cand = set()
        for v in values:
            hits = list(idx.with_value(v))
            cand |= set(sorted(hits, key=lambda p: -float(vec[p] @ fv))[:30])
        if dense or not cand:
            cand |= set(np.argsort(-(vec @ fv))[:10].tolist())
        cand = sorted(cand)
        texts = [sub + ("\nRelated facts: " + "; ".join(f) if (f := idx.facts(p, values)) else "") for p in cand]
        ls = dict(zip(cand, logsig(mdl.ce(list(zip(texts, (idx.text[p] for p in cand)))))))
        for p, s in ls.items():
            scored[i][p] = max(s, scored[i].get(p, -1e9))
        if i == len(hops) - 1:
            w = max(ls, key=ls.get)
            return [(None, ls[w], w)]
        excl = sub.lower() + " " + qlow + " " + " ".join(assign.values())
        best = {}  # entity -> best witness among the candidates that contain it
        for p in sorted(cand, key=lambda p: -ls[p])[:3]:
            for e in idx.ents[p]:
                if len(e) > 1 and e not in excl:
                    best.setdefault(e, p)
        for e in list(best):
            best[e] = max((p for p in cand if e in idx.ents[p]), key=ls.get)
        pre = {}
        for e, p in best.items():  # rank the domain by how well a fact (or sentence) naming e answers the sub-question
            ev = [" ".join(t) for t in idx.triples[p] if e in t[0].lower() or e in t[2].lower()]
            ev = ev or [s for s in re.split(r"(?<=[.!?])\s+", idx.text[p]) if e in s.lower()][:1]
            pre[e] = max(mdl.ce([(sub, x) for x in ev])) if ev else -1e9
        if not pre:  # no new entity in the witnesses: keep the path, the next hop falls back to its own anchors
            w = max(ls, key=ls.get)
            return [(None, ls[w], w)]
        return [(e, ls[best[e]], best[e]) for e in sorted(pre, key=lambda e: -pre[e])[:M]]

    partials = [({}, 0.0, [])]
    for i in range(len(hops)):
        new = [({**a, i: v} if v is not None else a, s + d, w + [p]) for a, s, w in partials for v, d, p in expand(i, a)]
        partials = sorted(new, key=lambda x: -x[1])[:beam]
    order = []
    for _, _, wits in partials[:5]:
        for p in wits:  # two hops can share a witness: keep it once
            if p is not None and p not in order:
                order.append(p)
    rrf = {}
    for sc in scored:
        for r, p in enumerate(sorted(sc, key=lambda p: -sc[p]), start=1):
            rrf[p] = rrf.get(p, 0) + 1 / (60 + r)
    order += [p for p in sorted(rrf, key=lambda p: -rrf[p]) if p not in order]
    seen = set(order)
    order += [p for p in np.argsort(-(vec @ mdl.query(q))).tolist() if p not in seen]
    return order, partials[0][1], partials[0][0]


# ---------------------------------------------------------------- evaluation helpers

def dev_samples(ds, limit=None):
    sys.argv = [sys.argv[0], "--dataset", ds, "--part", "dev"]
    _, _, samples, queries, gold_docs, _ = runner.load_dataset(runner.parse_args())
    return samples[:limit], queries[:limit], gold_docs[:limit]  # limit: smoke tests only


def baseline(ds):
    """Per-question gold ranks of HippoRAG 2 + CE kèm bộ ba + M2 (N=3), Luna filter cache: the reference of every gate."""
    sweep = json.load(open(ROOT / f"outputs/{ds}/sweep_m2_dev.json"))
    return sweep[next(k for k in sweep if k.endswith("empty_filter_facts=3"))]


def r_at(ranks, k=5):
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def compare(ds, ids, new, ref, label):
    groups = [("all", ids)]
    if ds == "musique":
        groups += [("3+4-hop", [i for i in ids if i.startswith(("3hop", "4hop"))]), ("3-hop", [i for i in ids if i.startswith("3hop")])]
    out = {}
    for g, gi in groups:
        d, p = paired_bootstrap([r_at(new[i]) - r_at(ref[i]) for i in gi])
        full_new, full_ref = np.mean([r_at(new[i]) == 1 for i in gi]), np.mean([r_at(ref[i]) == 1 for i in gi])
        out[g] = {"n": len(gi), "r5_ref": 100 * np.mean([r_at(ref[i]) for i in gi]), "r5_new": 100 * np.mean([r_at(new[i]) for i in gi]),
                  "delta": 100 * d, "p": p, "full5_ref": 100 * full_ref, "full5_new": 100 * full_new,
                  "r20_new": 100 * np.mean([r_at(new[i], 20) for i in gi])}
        o = out[g]
        print(f"{label} {g} n={o['n']}: R@5 {o['r5_ref']:.1f} -> {o['r5_new']:.1f} ({o['delta']:+.1f}, p={p:.3f}); "
              f"full@5 {o['full5_ref']:.1f} -> {o['full5_new']:.1f}; R@20 {o['r20_new']:.1f}", flush=True)
    return out


def run_skelbind(ds, idx, mdl, samples, queries, gold_docs, skeletons, M, dense):
    ranks, chains = {}, {}
    for n, (s, q, golds) in enumerate(zip(samples, queries, gold_docs)):
        order, score, assign = skelbind(idx, mdl, q, skeletons[s["id"]], M, dense)
        pos = {p: r for r, p in enumerate(order, start=1)}
        ranks[s["id"]] = [pos.get(idx.id_of_text.get(g)) for g in golds]
        chains[s["id"]] = {"score": score, "bound": assign}
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} CE pairs so far {mdl.pairs}", flush=True)
    return ranks, chains


def gold_skeleton(s):
    return [{"q": h["question"]} for h in s["question_decomposition"]]


# ---------------------------------------------------------------- steps

def p0(args):
    ds = "musique"
    idx, mdl = Index(ds), Models()
    vec = mdl.passage_vectors(idx)
    samples, queries, _ = dev_samples(ds, args.limit)
    forms = ["i_q", "ii_q_known_facts", "iii_filled_subq", "iv_filled_subq_facts"]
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
                hits = list(idx.with_value(bridge))
                cand = sorted(set(sorted(hits, key=lambda p: -float(vec[p] @ qv))[:50]) | set(top20))
                sub = fill(h["question"], {j: str(hops[j]["answer"]) for j in range(len(hops))})
                prev = gid[k]
                known = (idx.facts(prev, [bridge]) or [" ".join(t) for t in idx.triples[prev]][:3]) if prev is not None else []
                texts = {"i_q": [q] * len(cand), "ii_q_known_facts": [q + "\nKnown facts: " + "; ".join(known)] * len(cand),
                         "iii_filled_subq": [sub] * len(cand),
                         "iv_filled_subq_facts": [sub + ("\nRelated facts: " + "; ".join(f) if (f := idx.facts(p, [bridge])) else "") for p in cand]}
                row = {"id": s["id"], "hop": i, "reach": gid[i] in cand, "n_cand": len(cand)}
                for f in forms:
                    sc = dict(zip(cand, mdl.ce(list(zip(texts[f], (idx.text[p] for p in cand))))))
                    row[f] = 1 + sum(v > sc[gid[i]] for v in sc.values()) if gid[i] in sc else None
                rows.append(row)
        if len(rows) % 100 < 3:
            print(f"  links {len(rows)} CE pairs {mdl.pairs}", flush=True)
    reach = [r for r in rows if r["reach"]]
    summary = {"links": len(rows), "reachable": len(reach)}
    for f in forms:
        summary[f] = {"hit1": 100 * np.mean([r[f] == 1 for r in reach]), "hit5": 100 * np.mean([r[f] <= 5 for r in reach]),
                      "mrr": float(np.mean([1 / r[f] for r in reach]))}
        print(f"{f}: hit@1 {summary[f]['hit1']:.1f}  hit@5 {summary[f]['hit5']:.1f}  MRR {summary[f]['mrr']:.3f}  (reachable {len(reach)}/{len(rows)})")
    # Gate, fixed before the run; computed on reachable links (P0 asks whether the CE reads the state, P1 already measured reach).
    h = {f: summary[f]["hit1"] for f in forms}
    best_sb = max(h["iii_filled_subq"], h["iv_filled_subq_facts"])
    if max(h.values()) < 40:
        decision = "both_dead"
    elif h["ii_q_known_facts"] >= h["iv_filled_subq_facts"] - 5:
        decision = "factwalk"
    elif best_sb >= 60 and best_sb >= h["i_q"] + 25:
        decision = "skelbind"
    else:
        decision = "unclear"
    summary["decision"] = decision
    print("P0 decision:", decision)
    json.dump({"summary": summary, "rows": rows}, open(ROOT / "outputs/musique/skelbind_p0_dev.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO if decision == "skelbind" else STOP


def p3(args):
    ds = "musique"
    idx, mdl = Index(ds), Models()
    samples, queries, gold_docs = dev_samples(ds, args.limit)
    ref, skel = baseline(ds), {s["id"]: gold_skeleton(s) for s in samples}
    ids = [s["id"] for s in samples]
    res, runs = {}, {}
    for M, dense in [(3, True), (3, False), (5, True), (5, False)]:
        name = f"joint_M{M}_dense{int(dense)}"
        runs[name], _ = run_skelbind(ds, idx, mdl, samples, queries, gold_docs, skel, M, dense)
        res[name] = compare(ds, ids, runs[name], ref, name)
    best = max(res, key=lambda n: res[n]["3+4-hop"]["delta"])
    dense = best.endswith("dense1")
    runs["sequential"], _ = run_skelbind(ds, idx, mdl, samples, queries, gold_docs, skel, 1, dense)
    res["sequential"] = compare(ds, ids, runs["sequential"], ref, "sequential")
    d, p = paired_bootstrap([r_at(runs[best][i]) - r_at(runs["sequential"][i]) for i in ids if i.startswith(("3hop", "4hop"))])
    b = res[best]
    go = b["3+4-hop"]["delta"] >= 6.0 and b["3-hop"]["full5_new"] - b["3-hop"]["full5_ref"] >= 10
    decision = "go" if go else ("no_go" if b["3+4-hop"]["delta"] < 3.0 else "between")
    summary = {"best": best, "results": res, "joint_minus_sequential_34hop": 100 * d, "p": p,
               "novelty_joint_ok": 100 * d >= 1.5 and p < 0.05, "decision": decision}
    print(f"P3 best {best}; joint - sequential (3+4-hop R@5) {100 * d:+.1f} p={p:.3f}; decision {decision}")
    json.dump({"summary": summary, "ranks": runs}, open(ROOT / "outputs/musique/skelbind_p3_dev.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO if decision == "go" else STOP


PROMPT = """Decompose the multi-hop question into single-hop sub-questions, in the order they must be answered.
Refer to the answer of sub-question k as #k. Each sub-question asks for exactly one entity or value.
If the last step only compares earlier answers (e.g. which is earlier/larger), set "compare_last": true.
Reply with JSON only: {"hops": ["...", "..."], "compare_last": false}

Q: Who is the spouse of the director of the film Titanic?
{"hops": ["Who directed the film Titanic?", "Who is the spouse of #1?"], "compare_last": false}

Q: In which country is the university where the author of The Hobbit taught?
{"hops": ["Who is the author of The Hobbit?", "At which university did #1 teach?", "In which country is #2?"], "compare_last": false}

Q: What is the population of the city where the band that recorded Wonderwall was formed?
{"hops": ["Which band recorded Wonderwall?", "In which city was #1 formed?", "What is the population of #2?"], "compare_last": false}

Q: Which film came out first, Jaws or Alien?
{"hops": ["When was Jaws released?", "When was Alien released?", "Which is earlier, #1 or #2?"], "compare_last": true}

Q: """


def deepseek():
    sys.argv = [sys.argv[0], "--dataset", "musique"]
    args = runner.parse_args()
    config = runner.build_config(args, str(ROOT / "outputs/musique"))
    return runner._get_llm_class(replace(config, llm_name=DEEPSEEK, llm_base_url="https://api-sf1.deploy.com/api/v1",
                                         llm_api_key_env="DEPLOY_API_KEY", max_new_tokens=8192))


def skeletons_for(ds, samples, queries, workers=4):
    """DeepSeek skeleton per question (cached by the LLM cache; empty replies are not cached and come back empty)."""
    llm = deepseek()
    llm.cache_dir = str(ROOT / f"outputs/{ds}/llm_cache")
    llm.cache_file_name = str(ROOT / f"outputs/{ds}/llm_cache/{DEEPSEEK.replace('/', '_')}_cache.sqlite")

    def one(q):
        try:
            reply, meta, _ = llm.infer([{"role": "user", "content": PROMPT + q}])
        except ValueError as exc:
            return {"empty": True, "error": str(exc)[:200]}
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            obj = json.loads(m.group(0))
            hops = [{"q": str(h)} for h in obj["hops"] if str(h).strip()]
            if obj.get("compare_last") and hops:
                hops[-1]["compare"] = True
            return {"hops": hops, "finish": meta.get("finish_reason"), "out_tokens": meta.get("completion_tokens")} if hops else {"parse_error": reply[:200]}
        except (AttributeError, ValueError, KeyError, TypeError):
            return {"parse_error": reply[:200]}

    with ThreadPoolExecutor(workers) as pool:
        return dict(zip([s["id"] for s in samples], pool.map(one, queries)))


def structure(hops):
    return [tuple(sorted(refs(h["q"] if isinstance(h, dict) else h))) for h in hops]


def p2(args):
    ds = "musique"
    samples, queries, _ = dev_samples(ds)
    pairs = sorted(zip(samples, queries), key=lambda x: not x[0]["id"].startswith(("3hop", "4hop")))  # 3+4-hop first
    if args.limit:
        pairs = pairs[:args.limit]
    out = skeletons_for(ds, [s for s, _ in pairs], [q for _, q in pairs])
    path = ROOT / f"outputs/{ds}/skelbind_skeletons_dev.json"
    old = json.load(open(path)) if path.exists() else {}
    old.update(out)
    json.dump(old, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    deep = [s for s, _ in pairs if s["id"].startswith(("3hop", "4hop"))]
    ok = [s for s in deep if "hops" in out[s["id"]] and structure(out[s["id"]]["hops"]) == structure([h["question"] for h in s["question_decomposition"]])]
    empty = np.mean([out[s["id"]].get("empty", False) for s, _ in pairs])
    parse = np.mean(["parse_error" in out[s["id"]] for s, _ in pairs])
    acc = 100 * len(ok) / max(1, len(deep))
    finish = {}
    for v in out.values():
        finish[v.get("finish", "error" if v.get("empty") else "parse")] = finish.get(v.get("finish", "error" if v.get("empty") else "parse"), 0) + 1
    print(f"P2 n={len(pairs)} (3+4-hop {len(deep)}): structure correct {acc:.1f}%, empty {100 * empty:.1f}%, parse errors {100 * parse:.1f}%, finish {finish}")
    decision = "go" if acc >= 70 and 100 * empty < 5 else ("no_go" if acc < 50 else "between")
    print("P2 decision:", decision)
    return GO if decision == "go" else STOP


def e1(args):
    ds = args.dataset
    idx, mdl = Index(ds), Models()
    samples, queries, gold_docs = dev_samples(ds, args.limit)
    path = ROOT / f"outputs/{ds}/skelbind_skeletons_dev.json"
    have = json.load(open(path)) if path.exists() else {}
    todo = [(s, q) for s, q in zip(samples, queries) if "hops" not in have.get(s["id"], {})]
    if todo:
        have.update(skeletons_for(ds, [s for s, _ in todo], [q for _, q in todo]))
        json.dump(have, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    # Floor: a broken or empty skeleton falls back to the question as a single constraint (no PPR anywhere).
    skel = {s["id"]: have.get(s["id"], {}).get("hops") or [{"q": q}] for s, q in zip(samples, queries)}
    n_floor = sum("hops" not in have.get(s["id"], {}) for s in samples)
    p3sum = json.load(open(ROOT / "outputs/musique/skelbind_p3_dev.json"))["summary"]["best"]
    M, dense = int(re.search(r"M(\d)", p3sum).group(1)), p3sum.endswith("dense1")
    ranks, chains = run_skelbind(ds, idx, mdl, samples, queries, gold_docs, skel, M, dense)
    ids = [s["id"] for s in samples]
    res = compare(ds, ids, ranks, baseline(ds), f"E1 {ds} (M={M}, dense={dense}, floor {n_floor})")
    if ds == "musique":
        go = res["3+4-hop"]["delta"] >= 3.0 and res["3+4-hop"]["p"] < 0.05 and res["all"]["delta"] >= 1.5 and res["all"]["p"] < 0.05
    else:
        go = res["all"]["delta"] >= -0.5
    print(f"E1 {ds} decision:", "go" if go else "stop")
    json.dump({"summary": res, "config": {"M": M, "dense": dense, "floor": n_floor}, "ranks": ranks, "chains": chains},
              open(ROOT / f"outputs/{ds}/skelbind_e1_dev.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO if go else STOP


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["p0", "p2", "p3", "e1"])
    parser.add_argument("--dataset", default="musique")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    sys.exit({"p0": p0, "p2": p2, "p3": p3, "e1": e1}[a.step](a))
