"""BridgeLook $0 checks on MuSiQue dev; gates fixed before any run.

The bridge entity of a hop is found without an LLM: an extractive reader (deberta-v3-large-squad2) proposes spans from the
top-3 passages of the hop, and a cross-encoder lookahead keeps the span whose filled next sub-question finds the strongest
passage. Mode-2 CE input = the sub-question with the bridge filled in, no triples (P0: hit@1 79.4% vs 45.1% with triples).

Usage (from HippoRAG/), one GPU process at a time:
  .venv/bin/python reproduce/bridgelook.py c2      # reader: is the gold bridge among the spans?         (gate: top-3 >= 70%, top-1 >= 55%)
  .venv/bin/python reproduce/bridgelook.py c3      # CE lookahead vs reader top-1                         (gate: hit@1 >= 50% and >= +3, p < 0.05)
  .venv/bin/python reproduce/bridgelook.py c4a     # dump branch A rankings (HippoRAG 2 + CE kèm bộ ba + M2, Luna filter cache)
  .venv/bin/python reproduce/bridgelook.py c4      # full BridgeLook with gold skeletons vs branch A      (gate: R@5 >= +2.0 and 3+4-hop >= +3.0)
Exit code 0 = go, 3 = stop.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
from skelbind import GO, STOP, Index, Models, baseline, compare, dev_samples, fill, refs, r_at  # noqa: E402
from reproduce.analyze_runs import paired_bootstrap  # noqa: E402
from src.hipporag.utils.eval_utils import normalize_answer  # noqa: E402

READER = "deepset/deberta-v3-large-squad2"
OUT = ROOT / "outputs/musique"


def same(a, b):
    a, b = normalize_answer(str(a)), normalize_answer(str(b))
    return bool(a) and bool(b) and (a == b or a in b or b in a)


class Reader:
    def __init__(self, mdl):
        from transformers import pipeline
        self.qa = pipeline("question-answering", model=READER, device=0 if mdl.dev == "cuda" else -1,
                           torch_dtype=mdl.torch.float16 if mdl.dev == "cuda" else None)

    def spans(self, question, passages, k=5):
        """Top-k distinct spans over the passages, best reader score first: [(span, score, passage index)]."""
        best = {}
        for j, p in enumerate(passages):
            out = self.qa(question=question, context=p, top_k=k, max_answer_len=30, handle_impossible_answer=False)
            for o in out if isinstance(out, list) else [out]:
                key = normalize_answer(o["answer"])
                if key and o["score"] > best.get(key, ("", -1.0, 0))[1]:
                    best[key] = (o["answer"].strip(), float(o["score"]), j)
        return sorted(best.values(), key=lambda x: -x[1])[:k]


def snap(idx, span, pid):
    """Reader spans run long ("President Woodrow Wilson's veto."): use the longest KG entity of the source passage inside the span."""
    low = normalize_answer(span)
    inside = [e for e in idx.ents[pid] if len(e) > 2 and normalize_answer(e) and f" {normalize_answer(e)} " in f" {low} "]
    return max(inside, key=len) if inside else span.strip(" .,;:'\"")


def hop_candidates(idx, mdl, vec, sub, values, extra=(), use_index=True):
    """Candidates of a (filled) sub-question: passages containing the bound values (or its anchors) + BGE-M3 top-10."""
    fv = mdl.query(sub)
    cand = set(extra)
    for v in (values or idx.anchors(sub)) if use_index else ():
        cand |= set(sorted(idx.with_value(v.lower()), key=lambda p: -float(vec[p] @ fv))[:30])
    cand |= set(np.argsort(-(vec @ fv))[:10].tolist())
    cand = sorted(cand)
    return cand, np.asarray(mdl.ce([(sub, idx.text[p]) for p in cand]))  # mode 2: no triples


def links(samples, idx):
    """(sample, hop k answering the bridge, hop i using it, gold passage ids per hop) for every #k reference."""
    for s in samples:
        hops = s["question_decomposition"]
        gid = [idx.id_of_text.get(s["paragraphs"][h["paragraph_support_idx"]]["title"] + "\n" + s["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]) for h in hops]
        for i, h in enumerate(hops):
            for k in refs(h["question"]):
                if 0 <= k < i and gid[i] is not None:
                    yield s, k, i, gid


def bridge_spans(idx, mdl, reader, vec, hops, k, cache):
    """Spans for the bridge answered by hop k: its sub-question (earlier refs filled with gold answers), top-3 mode-2 passages."""
    gold = {j: str(hops[j]["answer"]) for j in range(len(hops))}
    sub = fill(hops[k]["question"], gold)
    if sub not in cache:
        prev = [gold[j] for j in refs(hops[k]["question"]) if j < k]
        cand, sc = hop_candidates(idx, mdl, vec, sub, prev)
        top = [cand[j] for j in np.argsort(-sc)[:3]]
        cache[sub] = (top, reader.spans(sub, [idx.text[p] for p in top]))
    return cache[sub]


def lookahead(idx, mdl, vec, hops, i, span_list, gold_fill):
    """Score of each candidate bridge: best mode-2 CE logit of hop i's sub-question filled with it."""
    scores = []
    for sp, _, _ in span_list:
        sub = fill(hops[i]["question"], {**gold_fill, **{j: sp for j in refs(hops[i]["question"]) if j not in gold_fill}})
        _, sc = hop_candidates(idx, mdl, vec, sub, [sp])
        scores.append(float(sc.max()))
    return scores


def c2(args):
    idx, mdl = Index("musique"), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    samples, _, _ = dev_samples("musique", args.limit)
    cache, rows = {}, []
    for s, k, i, gid in links(samples, idx):
        hops = s["question_decomposition"]
        top, spans = bridge_spans(idx, mdl, reader, vec, hops, k, cache)
        gold = hops[k]["answer"]
        oracle = reader.spans(fill(hops[k]["question"], {j: str(hops[j]["answer"]) for j in range(len(hops))}),
                              [idx.text[gid[k]]]) if gid[k] is not None else []
        rows.append({"id": s["id"], "k": k, "i": i, "gold_in_top3_passages": gid[k] in top,
                     "top1": bool(spans) and same(spans[0][0], gold), "top3": any(same(x[0], gold) for x in spans[:3]),
                     "top5": any(same(x[0], gold) for x in spans), "oracle_top1": bool(oracle) and same(oracle[0][0], gold),
                     "spans": [x[0] for x in spans]})
        if len(rows) % 100 == 0:
            print(f"  links {len(rows)}", flush=True)
    m = {key: 100 * np.mean([r[key] for r in rows]) for key in ("gold_in_top3_passages", "top1", "top3", "top5", "oracle_top1")}
    print(f"C2 links {len(rows)}: gold hop passage in top-3 {m['gold_in_top3_passages']:.1f}; bridge span top-1 {m['top1']:.1f}, "
          f"top-3 {m['top3']:.1f}, top-5 {m['top5']:.1f}; reader on the gold passage top-1 {m['oracle_top1']:.1f}")
    decision = "go" if m["top3"] >= 70 and m["top1"] >= 55 else ("stop" if m["top3"] < 50 else "between")
    print("C2 decision:", decision)
    json.dump({"summary": {**m, "decision": decision}, "rows": rows}, open(OUT / "bridgelook_c2_dev.json", "w"), indent=1)
    return GO if decision == "go" else STOP


def c3(args):
    idx, mdl = Index("musique"), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    samples, _, _ = dev_samples("musique", args.limit)
    cache, rows = {}, []
    for s, k, i, gid in links(samples, idx):
        hops = s["question_decomposition"]
        _, spans = bridge_spans(idx, mdl, reader, vec, hops, k, cache)
        if not spans:
            rows.append({"span_top1": False, "look": False, "next_hop_rank1": False})
            continue
        gold_fill = {j: str(hops[j]["answer"]) for j in range(len(hops)) if j != k}
        look = lookahead(idx, mdl, vec, hops, i, spans, gold_fill)
        pick = spans[int(np.argmax(look))][0]
        sub = fill(hops[i]["question"], {**gold_fill, k: pick})
        cand, sc = hop_candidates(idx, mdl, vec, sub, [pick])
        rows.append({"id": s["id"], "span_top1": same(spans[0][0], hops[k]["answer"]), "look": same(pick, hops[k]["answer"]),
                     "next_hop_rank1": cand[int(np.argmax(sc))] == gid[i], "pick": pick})
        if len(rows) % 100 == 0:
            print(f"  links {len(rows)}", flush=True)
    a, b = [r["span_top1"] for r in rows], [r["look"] for r in rows]
    d, p = paired_bootstrap([float(y) - float(x) for x, y in zip(a, b)])
    hit, base = 100 * np.mean(b), 100 * np.mean(a)
    nxt = 100 * np.mean([r["next_hop_rank1"] for r in rows])
    print(f"C3 links {len(rows)}: bridge hit@1 lookahead {hit:.1f} vs reader top-1 {base:.1f} ({100 * d:+.1f}, p={p:.3f}); "
          f"next-hop gold at rank 1 with the picked bridge {nxt:.1f}")
    go = hit >= 50 and 100 * d >= 3 and p < 0.05
    print("C3 decision:", "go" if go else "stop")
    json.dump({"summary": {"lookahead": hit, "span_top1": base, "delta": 100 * d, "p": p, "next_hop_rank1": nxt, "go": go}, "rows": rows},
              open(OUT / "bridgelook_c3_dev.json", "w"), indent=1, default=str)
    return GO if go else STOP


def c4a(args):
    """Branch A rankings (top-50 passage ids) of the baseline: HippoRAG 2 + CE kèm bộ ba + M2 (N=3), Luna filter cache only."""
    import main as runner
    from src.hipporag.HippoRAG import HippoRAG
    sys.argv = [sys.argv[0], "--dataset", "musique", "--qa_llm_name", "gpt-6-luna", "--part", "dev"]
    rargs = runner.parse_args()
    save_dir, docs, samples, queries, _, _ = runner.load_dataset(rargs)
    config = runner.build_config(rargs, save_dir)
    config.rerank_model_name, config.rerank_pool, config.rerank_weight, config.rerank_link_weight = "BAAI/bge-reranker-v2-m3", 20, 0.0, 2.0
    config.empty_filter_facts = 3
    idx = Index("musique")
    with HippoRAG(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, rargs, config)
        cached = rag.rerank_filter.llm_infer_fn

        def cache_only(*a, **k):
            reply = cached(*a, **k)
            if not reply[2]:
                raise RuntimeError("cache miss: branch A must reuse the Luna filter cache ($0)")
            return reply

        rag.rerank_filter.llm_infer_fn = cache_only
        sols = rag.retrieve(queries, num_to_retrieve=50)
    lists = {s["id"]: [idx.id_of_text[t] for t in sol.docs] for s, sol in zip(samples, sols)}
    json.dump(lists, open(OUT / "bridgelook_branchA_dev.json", "w"))
    print("branch A lists:", len(lists))
    return GO


def bridge_branch(idx, mdl, reader, vec, samples, A, skeletons, use_snap=True, use_index=True):
    """Bridge branch per question: mode-2 CE per hop, reader top-1 bridge snapped to a KG entity; returns ranked lists and
    the reader score of the weakest bridge (gate signal). skeletons: question id -> list of sub-questions with #k."""
    blists, margins = {}, {}
    for n, s in enumerate(samples):
        hops = [{"question": q} for q in skeletons.get(s["id"]) or []]
        bound, wits, others, margin = {}, [], {}, []
        for i, h in enumerate(hops):
            sub = fill(h["question"], bound)
            prev = [bound[j] for j in refs(h["question"]) if j in bound]
            cand, sc = hop_candidates(idx, mdl, vec, sub, prev, extra=A[s["id"]][:20] if i == 0 else (), use_index=use_index)
            order = [cand[j] for j in np.argsort(-sc)]
            wits.append(order[0])
            for r, p in enumerate(order):
                others[p] = others.get(p, 0) + 1 / (60 + r + 1)
            if i < len(hops) - 1 and any(k == i for j in range(i + 1, len(hops)) for k in refs(hops[j]["question"])):
                spans = reader.spans(sub, [idx.text[p] for p in order[:3]])
                if spans:  # C3 failed: the lookahead picked worse bridges than the reader's top-1, so the top-1 is kept
                    margin.append(spans[0][1])
                    bound[i] = snap(idx, spans[0][0], order[spans[0][2]]) if use_snap else spans[0][0].strip(" .,;:'\"")
        blists[s["id"]] = list(dict.fromkeys(wits + sorted(others, key=lambda p: -others[p])))
        margins[s["id"]] = min(margin) if margin else None
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} CE pairs {mdl.pairs}", flush=True)
    return blists, margins


def merge_lists(a, blist, margin, tau, gate, floor=3):
    """Branch A keeps its top-floor; the rest is RRF of A and the bridge branch (skipped when gated and the bridge is unsure)."""
    if gate and (margin is None or margin < tau) or not blist:
        return a
    head = a[:floor]
    rrf = {}
    for lst in (a, blist):
        for r, p in enumerate([p for p in lst if p not in head], start=1):
            rrf[p] = rrf.get(p, 0) + 1 / (60 + r)
    return head + sorted(rrf, key=lambda p: -rrf[p])


def c4(args):
    idx, mdl = Index("musique"), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    samples, queries, gold_docs = dev_samples("musique", args.limit)
    A = json.load(open(OUT / "bridgelook_branchA_dev.json"))
    ref = baseline("musique")
    ids = [s["id"] for s in samples]
    gid = lambda s: [idx.id_of_text.get(g) for g in s]
    a_ranks = {s["id"]: [A[s["id"]].index(p) + 1 if p in A[s["id"]] else None for p in gid(g)] for s, g in zip(samples, gold_docs)}
    same_as_ref = np.mean([[min(r or 99, 99) <= 5 for r in a_ranks[i]] == [min(r or 99, 99) <= 5 for r in ref[i]] for i in ids])
    print(f"branch A reproduces the reference top-5 on {100 * same_as_ref:.1f}% of questions", flush=True)
    blists, margins = bridge_branch(idx, mdl, reader, vec, samples, A, {s["id"]: [h["question"] for h in s["question_decomposition"]] for s in samples})
    known = [m for m in margins.values() if m is not None]
    tau = float(np.median(known)) if known else 0.0  # fixed before the run: median reader score of the bridge on dev

    def merged(qid, gate):
        return merge_lists(A[qid], blists[qid], margins[qid], tau, gate)

    res = {}
    for name, gate in (("gated", True), ("always", False)):
        ranks = {}
        for s, g in zip(samples, gold_docs):
            lst = merged(s["id"], gate)
            pos = {p: r for r, p in enumerate(lst, start=1)}
            ranks[s["id"]] = [pos.get(p) for p in gid(g)]
        res[name] = compare("musique", ids, ranks, a_ranks, f"C4 {name} (tau={tau:.2f})")
    g = res["gated"]
    go = g["all"]["delta"] >= 2.0 and g["3+4-hop"]["delta"] >= 3.0
    decision = "go" if go else ("stop" if g["3+4-hop"]["delta"] < 1.5 else "between")
    print("C4 decision:", decision)
    json.dump({"summary": res, "tau": tau, "decision": decision, "margins": margins},
              open(OUT / "bridgelook_c4_dev.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO if decision == "go" else STOP


HOPS_INSTRUCTION = ("\n\nAlso decompose the question into single-hop sub-questions, in the order they must be answered; refer to the "
                    "answer of sub-question k as #k. After the field `[[ ## fact_after_filter ## ]]`, output the field `[[ ## hops ## ]]` "
                    "with a JSON list of strings, e.g. [\"Who directed the film Titanic?\", \"Who is the spouse of #1?\"], "
                    "and then end with the marker for `[[ ## completed ## ]]`.")
DEEPSEEK = "deepseek-ai/deepseek-v4.1-flash-1017"
LLM = os.environ.get("BL_LLM", DEEPSEEK)  # other online LLM (e.g. GLM): same frozen config, outputs get BL_TAG as a suffix
TAG = os.environ.get("BL_TAG", "")


def parse_hops(reply):
    m = re.search(r"\[\[\s*##\s*hops\s*##\s*\]\](.*?)(\[\[\s*##|$)", reply or "", re.S)
    if not m:
        return None
    try:
        hops = json.JSONDecoder().raw_decode(m.group(1).strip())[0]
        return [str(h) for h in hops if str(h).strip()] or None
    except (ValueError, TypeError):
        return None


def d1a(args):
    """Branch A with DeepSeek on the dev split, twice: the old filter prompt (reference, cached) and the merged filter+skeleton prompt (paid)."""
    import main as runner
    from concurrent.futures import ThreadPoolExecutor
    from src.hipporag.HippoRAG import HippoRAG
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    legacy = ["--adopt_legacy_openie", "true"] if ds == "musique" else []
    sys.argv = [sys.argv[0], "--dataset", ds, *legacy, "--qa_llm_name", LLM, "--qa_llm_base_url",
                "https://api-sf1.deploy.com/api/v1", "--qa_llm_api_key_env", "DEPLOY_API_KEY", "--qa_max_new_tokens", "8192", "--part", args.part]
    rargs = runner.parse_args()
    save_dir, docs, samples, queries, _, _ = runner.load_dataset(rargs)
    samples, queries = samples[:args.limit], queries[:args.limit]  # limit: smoke tests only
    config = runner.build_config(rargs, save_dir)
    config.rerank_model_name, config.rerank_pool, config.rerank_weight, config.rerank_link_weight = "BAAI/bge-reranker-v2-m3", 20, 0.0, 2.0
    config.empty_filter_facts = 3
    idx = Index(ds)
    out = {}
    with HippoRAG(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, rargs, config)
        flt = rag.rerank_filter
        out["A_old"] = {s["id"]: [idx.id_of_text[t] for t in sol.docs] for s, sol in zip(samples, rag.retrieve(queries, num_to_retrieve=50))}
        hops, usage = {}, {"in": 0, "out": 0, "empty": 0, "calls": 0}
        old_call = flt.llm_call

        def merged_call(question, fact_before_filter):
            from copy import deepcopy
            messages = deepcopy(flt.message_template)
            messages.append({"role": "user", "content": flt.one_input_template.format(question=question, fact_before_filter=fact_before_filter) + HOPS_INSTRUCTION})
            reply, meta, cached = flt.llm_infer_fn(messages=messages, **flt.default_gen_kwargs)
            if not cached:
                usage["calls"] += 1
                usage["in"] += meta.get("prompt_tokens", 0)
                usage["out"] += meta.get("completion_tokens", 0)
            usage["empty"] += not reply
            hops[question] = parse_hops(reply)
            return reply

        flt.llm_call = merged_call
        with ThreadPoolExecutor(4) as pool:  # warm the cache in parallel; retrieve() below then reads it
            list(pool.map(lambda q: rag.rerank_facts(q, rag.get_fact_scores(q)), queries))
        print("merged calls (uncached):", usage, flush=True)
        out["A_new"] = {s["id"]: [idx.id_of_text[t] for t in sol.docs] for s, sol in zip(samples, rag.retrieve(queries, num_to_retrieve=50))}
        flt.llm_call = old_call
    out["hops"] = {s["id"]: hops.get(q) for s, q in zip(samples, queries)}
    out["usage"] = usage
    json.dump(out, open(out_dir / f"bridgelook_d1_{args.part}{TAG}.json", "w"))
    return GO


def d1b(args):
    """Gates of D1: merged filter vs old filter (branch A), skeleton structure vs gold, BridgeLook with DeepSeek skeletons vs old-filter A."""
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    if args.part == "dev":
        samples, _, gold_docs = dev_samples(ds, args.limit)
    else:
        import main as runner
        sys.argv = [sys.argv[0], "--dataset", ds, "--part", args.part]
        _, _, samples, _, gold_docs, _ = runner.load_dataset(runner.parse_args())
    d1 = json.load(open(out_dir / f"bridgelook_d1_{args.part}{TAG}.json"))
    ids = [s["id"] for s in samples]
    gid = lambda g: [idx.id_of_text.get(x) for x in g]
    ranks = lambda L: {s["id"]: [L[s["id"]].index(p) + 1 if p in L[s["id"]] else None for p in gid(g)] for s, g in zip(samples, gold_docs)}
    old, new = ranks(d1["A_old"]), ranks(d1["A_new"])
    f = compare(ds, ids, new, old, "D1 filter: merged prompt vs old prompt (branch A)")
    deep = [s for s in samples if s["id"].startswith(("3hop", "4hop"))] if ds == "musique" else []  # 2Wiki ids also start with 4hop
    struct = lambda hs: [tuple(sorted(refs(h))) for h in hs]
    ok = [s for s in deep if d1["hops"].get(s["id"]) and struct(d1["hops"][s["id"]]) == struct([h["question"] for h in s["question_decomposition"]])]
    acc = 100 * len(ok) / len(deep) if deep else float("nan")  # gold decompositions exist only for MuSiQue
    empty = 100 * np.mean([not d1["hops"].get(i) for i in ids])
    print(f"D1 skeleton: structure correct on 3+4-hop {acc:.1f}% ({len(ok)}/{len(deep)}); missing/empty skeleton {empty:.1f}%; usage {d1['usage']}", flush=True)
    blists, margins = bridge_branch(idx, mdl, reader, vec, samples, d1["A_new"], d1["hops"])
    known = [m for m in margins.values() if m is not None]
    tau = float(np.median(known)) if known else 0.0
    if args.part != "dev":  # the gated ablation keeps the threshold fixed on dev
        tau = json.load(open(out_dir / "bridgelook_d1b_dev.json"))["tau"]
    json.dump({"base": {i: d1["A_old"][i][:5] for i in ids},
               "bridgelook": {i: merge_lists(d1["A_new"][i], blists[i], margins[i], tau, False)[:5] for i in ids}},
              open(out_dir / f"bridgelook_top5_{args.part}{TAG}.json", "w"))
    res = {}
    for name, gate in (("always", False), ("gated", True)):
        r = {}
        for s, g in zip(samples, gold_docs):
            pos = {p: k for k, p in enumerate(merge_lists(d1["A_new"][s["id"]], blists[s["id"]], margins[s["id"]], tau, gate), start=1)}
            r[s["id"]] = [pos.get(p) for p in gid(g)]
        res[name] = compare(ds, ids, r, old, f"D1 BridgeLook {name} vs old-filter A (tau={tau:.2f})")
    b = res["always"]
    if ds == "musique":
        gates = {"filter": f["all"]["delta"] >= -1.0, "skeleton": acc >= 70 and empty < 5,
                 "bridgelook": b["3+4-hop"]["delta"] >= 3.0 and b["3+4-hop"]["p"] < 0.05 and b["all"]["delta"] >= 1.5 and b["all"]["p"] < 0.05}
    else:  # fewer-hop datasets: the floor must hold (pre-registered: no drop of more than 0.5 R@5)
        gates = {"filter": f["all"]["delta"] >= -1.0, "bridgelook": b["all"]["delta"] >= -0.5}
    print("D1 gates:", gates)
    json.dump({"filter": f, "skeleton_acc": acc, "empty": empty, "bridgelook": res, "tau": tau, "gates": gates},
              open(out_dir / f"bridgelook_d1b_{args.part}{TAG}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO if all(gates.values()) else STOP



def abl(args):
    """Ablation of the frozen bridge branch, R@5 only, no LLM: skeletons and branch A come from d1a. Report-only: nothing here changes the frozen config."""
    import main as runner
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    sys.argv = [sys.argv[0], "--dataset", ds, "--part", args.part]
    _, _, samples, _, gold_docs, _ = runner.load_dataset(runner.parse_args())
    samples, gold_docs = samples[:args.limit], gold_docs[:args.limit]
    idx, mdl = Index(ds), Models()
    reader, vec = Reader(mdl), mdl.passage_vectors(idx)
    d1 = json.load(open(out_dir / f"bridgelook_d1_{args.part}{TAG}.json"))
    ids = [s["id"] for s in samples]
    path = out_dir / f"bridgelook_abl_{args.part}{TAG}.json"
    saved = json.load(open(path)) if path.exists() and not args.limit else {}  # a restart keeps the finished runs
    runs = {"full": {}, "no_snap": {"use_snap": False}, "no_index": {"use_index": False}}
    for name, kw in runs.items():
        if name not in saved:
            saved[name] = bridge_branch(idx, mdl, reader, vec, samples, d1["A_new"], d1["hops"], **kw)[0]
            if not args.limit:
                json.dump(saved, open(path, "w"))
            print(f"ABL {ds} run {name} done", flush=True)
    full = saved["full"]
    lists = {"frozen": lambda i: merge_lists(d1["A_new"][i], full[i], None, 0, False),
             "no_bridge_branch": lambda i: d1["A_new"][i],
             "bridge_branch_alone": lambda i: full[i],
             "no_snap": lambda i: merge_lists(d1["A_new"][i], saved["no_snap"][i], None, 0, False),
             "no_entity_index": lambda i: merge_lists(d1["A_new"][i], saved["no_index"][i], None, 0, False),
             **{f"floor_{k}": (lambda i, k=k: merge_lists(d1["A_new"][i], full[i], None, 0, False, floor=k)) for k in (0, 1, 2)}}
    gid = lambda g: [idx.id_of_text.get(x) for x in g]
    ranks = {}
    for name, fn in lists.items():
        ranks[name] = {}
        for s, g in zip(samples, gold_docs):
            pos = {p: k for k, p in enumerate(fn(s["id"]), start=1)}
            ranks[name][s["id"]] = [pos.get(p) for p in gid(g)]
    if not args.limit:  # the rerun must reproduce the frozen top-5, otherwise the ablation compares against a different system
        top5 = json.load(open(out_dir / f"bridgelook_top5_{args.part}{TAG}.json"))["bridgelook"]
        same5 = np.mean([lists["frozen"](i)[:5] == top5[i] for i in ids])
        print(f"ABL {ds}: rerun reproduces the frozen top-5 on {100 * same5:.1f}% of questions", flush=True)
    res = {}
    for name in lists:
        if name != "frozen":
            res[name] = compare(ds, ids, ranks[name], ranks["frozen"], f"ABL {name} vs frozen")
            win = sum(r_at(ranks[name][i]) > r_at(ranks["frozen"][i]) for i in ids)
            loss = sum(r_at(ranks[name][i]) < r_at(ranks["frozen"][i]) for i in ids)
            res[name]["win_loss"] = [win, loss]
            print(f"  {name}: questions better {win}, worse {loss}", flush=True)
    if not args.limit:
        json.dump(res, open(out_dir / f"bridgelook_abl_summary_{args.part}{TAG}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return GO


def read(args):
    """EM/F1: DeepSeek reads the frozen top-5 of the reference and of BridgeLook with HippoRAG's original QA prompt (4 threads)."""
    import main as runner
    from concurrent.futures import ThreadPoolExecutor
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.evaluation.qa_eval import QAExactMatch, QAF1Score
    from src.hipporag.utils.misc_utils import QuerySolution
    ds, out_dir = args.dataset, ROOT / f"outputs/{args.dataset}"
    legacy = ["--adopt_legacy_openie", "true"] if ds == "musique" else []
    sys.argv = [sys.argv[0], "--dataset", ds, *legacy, "--qa_llm_name", LLM, "--qa_llm_base_url", "https://api-sf1.deploy.com/api/v1",
                "--qa_llm_api_key_env", "DEPLOY_API_KEY", "--qa_max_new_tokens", "8192", "--part", args.part]
    rargs = runner.parse_args()
    save_dir, docs, samples, queries, _, gold_answers = runner.load_dataset(rargs)
    config = runner.build_config(rargs, save_dir)
    idx = Index(ds)
    top5 = json.load(open(out_dir / f"bridgelook_top5_{args.part}{TAG}.json"))
    keep = [k for k, s in enumerate(samples) if s["id"] in top5["base"]]  # smoke tests write fewer questions
    samples, queries, gold_answers = [samples[k] for k in keep], [queries[k] for k in keep], [gold_answers[k] for k in keep]
    res, rows = {}, {}
    with HippoRAG(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, rargs, config)
        for name in ("base", "bridgelook"):
            sols = [QuerySolution(question=q, docs=[idx.text[p] for p in top5[name][s["id"]]]) for s, q in zip(samples, queries)]
            chunks = [sols[k::4] for k in range(4)]
            with ThreadPoolExecutor(4) as pool:
                done = [r[0] for r in pool.map(rag.qa, chunks)]  # qa() returns new solutions, it does not fill its input
            answers = [""] * len(sols)
            for k, chunk in enumerate(done):
                for j, sol in enumerate(chunk):
                    answers[k + 4 * j] = sol.answer or ""
            golds = [list(g) for g in gold_answers]
            _, em = QAExactMatch().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
            _, f1 = QAF1Score().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
            rows[name] = {s["id"]: {"answer": a, "em": e["ExactMatch"], "f1": f["F1"]} for s, a, e, f in zip(samples, answers, em, f1)}
            res[name] = {"EM": 100 * np.mean([r["em"] for r in rows[name].values()]), "F1": 100 * np.mean([r["f1"] for r in rows[name].values()]),
                         "empty": 100 * np.mean([not r["answer"].strip() for r in rows[name].values()])}
    ids = list(rows["base"])
    for m in ("em", "f1"):
        d, p = paired_bootstrap([rows["bridgelook"][i][m] - rows["base"][i][m] for i in ids])
        res[f"delta_{m}"], res[f"p_{m}"] = 100 * d, p
    print(f"READ {ds} {args.part}: base EM {res['base']['EM']:.1f} F1 {res['base']['F1']:.1f} (empty {res['base']['empty']:.1f}%) | "
          f"BridgeLook EM {res['bridgelook']['EM']:.1f} F1 {res['bridgelook']['F1']:.1f} (empty {res['bridgelook']['empty']:.1f}%) | "
          f"dEM {res['delta_em']:+.1f} p={res['p_em']:.3f} dF1 {res['delta_f1']:+.1f} p={res['p_f1']:.3f}")
    json.dump({"summary": res, "rows": rows}, open(out_dir / f"bridgelook_read_{args.part}{TAG}.json", "w"), indent=1)
    return GO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["c2", "c3", "c4a", "c4", "d1a", "d1b", "read", "abl"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset", default="musique")  # d1a/d1b/read only
    parser.add_argument("--part", default="dev")  # d1a/d1b/read: dev while designing, test once with the frozen config
    a = parser.parse_args()
    sys.exit({"c2": c2, "c3": c3, "c4a": c4a, "c4": c4, "d1a": d1a, "d1b": d1b, "read": read, "abl": abl}[a.step](a))
