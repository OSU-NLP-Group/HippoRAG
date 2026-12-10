"""Gate for the ACO + PPR idea: where do gold passages sit relative to the PPR seeds, and do query-fact scores light the path? ($0: filter replies cached)

For every gold passage: its PPR rank, hop distance to the nearest phrase seed, and the bottleneck (lowest) query-fact score
percentile of the fact edges on that shortest path. If golds outside the top-20 are far away or only reachable through
low-scored edges, re-weighting PPR edges (with or without pheromone) has nothing to win.

Usage: .venv/bin/python reproduce/aco_diagnosis.py <dataset> [dev|test]   -> outputs/<dataset>/aco_diagnosis_<part>.json
"""
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402
from src.hipporag.utils.misc_utils import compute_mdhash_id  # noqa: E402

dataset = sys.argv[1]
part = sys.argv[2] if len(sys.argv) > 2 else "dev"
sys.argv = [sys.argv[0], "--dataset", dataset, "--qa_llm_name", "gpt-6-luna", "--part", part]
args = runner.parse_args()
save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
config = runner.build_config(args, save_dir)
captured = {}
with HippoRAG(global_config=config) as rag:
    rag.index(docs)
    runner.setup_online(rag, args, config)
    cached = rag.rerank_filter.llm_infer_fn

    def cache_only(*a, **k):
        reply = cached(*a, **k)
        if not reply[2]:
            raise RuntimeError("cache miss")
        return reply

    rag.rerank_filter.llm_infer_fn = cache_only
    orig_search, orig_ppr = rag.graph_search_with_fact_entities, rag.run_ppr
    last_query = [None]

    def spy_search(**k):
        last_query[0] = k["query"]
        captured[k["query"]] = {"qfs": np.asarray(k["query_fact_scores"], dtype=np.float32)}
        return orig_search(**k)

    def spy_ppr(reset_prob, damping=0.5, **k):
        ids, scores = orig_ppr(reset_prob, damping, **k)
        cap = captured[last_query[0]]
        cap["seeds"] = np.flatnonzero(np.nan_to_num(reset_prob) > 0)
        cap["ranking"] = np.array(ids)  # copy: never alias a buffer reused across queries
        return ids, scores

    rag.graph_search_with_fact_entities, rag.run_ppr = spy_search, spy_ppr
    rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)

    g = rag.graph
    passage_vids = set(rag.passage_node_idxs)
    # fact edge id -> fact indices (one entity pair can carry several facts)
    edge_facts = defaultdict(list)
    for i, key in enumerate(rag.fact_node_keys):
        s, _, o = ast.literal_eval(rag.fact_embedding_store.get_row(key)["content"])
        u = rag.node_name_to_vertex_idx.get(compute_mdhash_id(content=s, prefix="entity-"))
        v = rag.node_name_to_vertex_idx.get(compute_mdhash_id(content=o, prefix="entity-"))
        if u is not None and v is not None and u != v:
            eid = g.get_eid(u, v, directed=False, error=False)
            if eid >= 0:
                edge_facts[eid].append(i)
    fact_eids = np.fromiter(edge_facts, dtype=int)
    text2id = {rag.chunk_embedding_store.get_row(k)["content"]: i for i, k in enumerate(rag.passage_node_keys)}

    out = {}
    for sample, query, golds in zip(samples, queries, gold_docs):
        cap = captured.get(query)
        if not cap or "ranking" not in cap:  # empty filter -> dense fallback, no PPR
            out[sample["id"]] = None
            continue
        rank_of = np.empty(len(cap["ranking"]), dtype=int)
        rank_of[cap["ranking"]] = np.arange(len(cap["ranking"]))
        eta = {e: max(cap["qfs"][i] for i in edge_facts[e]) for e in fact_eids}
        eta_sorted = np.sort(np.fromiter(eta.values(), dtype=np.float32))
        phrase_seeds = [v for v in cap["seeds"] if v not in passage_vids]
        rows = []
        for gtext in golds:
            d = text2id[gtext]
            vid = rag.passage_node_idxs[d]
            dist = g.distances(source=[vid], target=phrase_seeds, mode="all")[0] if phrase_seeds else []
            hops = min(dist) if dist else float("inf")
            bottleneck = None
            if np.isfinite(hops):
                path = g.get_shortest_paths(vid, to=phrase_seeds[int(np.argmin(dist))], mode="all", output="epath")[0]
                pct = [float(np.searchsorted(eta_sorted, eta[e]) / len(eta_sorted)) for e in path if e in eta]
                bottleneck = min(pct) if pct else None  # None: path uses only passage/synonym edges
            rows.append({"rank": int(rank_of[d]) + 1, "hops": hops if np.isfinite(hops) else None, "bottleneck_pct": bottleneck})
        out[sample["id"]] = rows

path = Path(save_dir) / f"aco_diagnosis_{part}.json"
json.dump(out, open(path, "w"))


def summarize(name, rows):
    rows = [r for r in rows]
    if not rows:
        return
    hops = [r["hops"] for r in rows]
    bn = [r["bottleneck_pct"] for r in rows if r["bottleneck_pct"] is not None]
    hist = {h: hops.count(h) for h in sorted(set(hops), key=lambda x: (x is None, x))}
    print(f"  {name}: n={len(rows)} hops={hist} "
          f"bottleneck_pct median={np.median(bn) if bn else float('nan'):.2f} share>=0.9={np.mean(np.array(bn) >= 0.9) if bn else float('nan'):.2f} (n_with_fact_edge={len(bn)})")


print("saved", path, len(out), "| empty filter:", sum(v is None for v in out.values()))
for group, keep in [("all", lambda q: True), ("3+4-hop", lambda q: q.startswith(("3hop", "4hop")))]:
    rows = [r for q, v in out.items() if v and keep(q) for r in v]
    print(group)
    summarize("gold in top-20", [r for r in rows if r["rank"] <= 20])
    summarize("gold rank 21-200", [r for r in rows if 20 < r["rank"] <= 200])
    summarize("gold rank >200", [r for r in rows if r["rank"] > 200])
