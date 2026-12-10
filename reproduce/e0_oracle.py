"""E0 for the passage-side variant ($0: filter replies cached), triple-augmented CE config (pool 20, rerank_weight 0, link weight 2).

(a) gold passages in the PPR top-20 that the CE drops out of the top-5: linked (a filtered fact shares an entity) or not;
(b) oracle: gold passages at PPR rank 21-200 replace the last non-gold pool slots; does the CE then lift them into the top-5?
(c) edge types of the graph (synonym vs fact vs passage edges).
If (b) rarely reaches the top-5, widening the candidate pool (entity expansion, title edges) cannot pay off.

Usage: .venv/bin/python reproduce/e0_oracle.py <dataset> [dev|test]   -> outputs/<dataset>/e0_oracle_<part>.json
"""
import json
import sys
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
config.rerank_model_name, config.rerank_pool, config.rerank_weight, config.rerank_link_weight = "BAAI/bge-reranker-v2-m3", 20, 0.0, 2.0
out = {}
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
    text2id = {rag.chunk_embedding_store.get_row(k)["content"]: i for i, k in enumerate(rag.passage_node_keys)}
    gold_of = {q: [text2id[g] for g in golds] for q, golds in zip(queries, gold_docs)}
    original = rag.rerank_passages
    oracle = [False]

    def spy(query, sorted_doc_ids, top_k_facts=None):
        ids = sorted_doc_ids.tolist()
        golds = gold_of[query]
        rec = out.setdefault(query, {})
        if oracle[0]:
            late = [g for g in golds if 20 <= ids.index(g) < 200]
            pool = ids[:20]
            slots = [i for i in range(19, -1, -1) if pool[i] not in golds][:len(late)]
            for i, g in zip(slots, late):
                pool[i] = g
            ids = pool + [d for d in ids if d not in pool]
            sorted_doc_ids = np.asarray(ids, dtype=sorted_doc_ids.dtype)
            rec["inserted"] = late
        order, scores = original(query, sorted_doc_ids, top_k_facts)
        top5 = order[:5].tolist()
        rag.entities_of_passages(np.asarray([], dtype=int))
        fact_ents = [{compute_mdhash_id(content=f[0].lower(), prefix="entity-"), compute_mdhash_id(content=f[2].lower(), prefix="entity-")} for f in top_k_facts or []]
        linked = lambda d: any(e & rag._chunk_entities.get(rag.passage_node_keys[d], set()) for e in fact_ents)
        rec["oracle" if oracle[0] else "plain"] = {
            "ppr_rank": {g: ids.index(g) + 1 for g in golds} if not oracle[0] else None,
            "top5": [g for g in golds if g in top5],
            "linked": {g: linked(g) for g in golds},
        }
        return order, scores

    rag.rerank_passages = spy
    rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)
    oracle[0] = True
    rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)

    g = rag.graph
    passage_vids = set(rag.passage_node_idxs)
    n_passage = sum(e.source in passage_vids or e.target in passage_vids for e in g.es)
    fact_pairs = set()
    for key in rag.fact_node_keys:
        s, _, o = __import__("ast").literal_eval(rag.fact_embedding_store.get_row(key)["content"])
        u = rag.node_name_to_vertex_idx.get(compute_mdhash_id(content=s, prefix="entity-"))
        v = rag.node_name_to_vertex_idx.get(compute_mdhash_id(content=o, prefix="entity-"))
        if u is not None and v is not None and u != v:
            fact_pairs.add(tuple(sorted((u, v))))
    n_fact = sum(tuple(sorted((e.source, e.target))) in fact_pairs for e in g.es)
    edges = {"total": g.ecount(), "passage": n_passage, "fact": n_fact, "synonym_only": g.ecount() - n_passage - n_fact}

ids_of = {q: s["id"] for q, s in zip(queries, samples)}
path = Path(save_dir) / f"e0_oracle_{part}.json"
json.dump({"edges": edges, "per_query": {ids_of[q]: {k: v for k, v in r.items()} for q, r in out.items()}}, open(path, "w"), default=str)
print("saved", path, "| edges:", edges)
for group, keep in [("all", lambda i: True), ("3+4-hop", lambda i: i.startswith(("3hop", "4hop")))]:
    rows = [(ids_of[q], r) for q, r in out.items() if keep(ids_of[q]) and "plain" in r and "oracle" in r]
    r5 = np.mean([len(r["plain"]["top5"]) / len(r["plain"]["linked"]) for _, r in rows])  # per-question mean, as in the sweeps
    r5o = np.mean([len(r["oracle"]["top5"]) / len(r["oracle"]["linked"]) for _, r in rows])
    ins = [(g, g in r["oracle"]["top5"], r["oracle"]["linked"][g]) for _, r in rows for g in r.get("inserted", [])]
    dropped = [r["plain"]["linked"][g] for _, r in rows for g, rk in r["plain"]["ppr_rank"].items() if rk <= 20 and g not in r["plain"]["top5"]]
    print(f"{group}: questions={len(rows)} R@5 {100 * r5:.1f} -> oracle {100 * r5o:.1f} | inserted golds {len(ins)}, "
          f"reach top-5 {sum(x[1] for x in ins)} (linked {sum(x[2] for x in ins)}; linked&top5 {sum(x[1] and x[2] for x in ins)}) | "
          f"top-20 golds dropped from top-5: {len(dropped)} (linked {sum(dropped)})")
