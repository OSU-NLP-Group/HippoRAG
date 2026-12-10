"""M3/M4 gate ($0: filter replies cached): do evidence chains reach gold passages that no filtered fact links?

Runs the triple-augmented CE config with chains on (beam 4, depth 3, 1 chain per candidate) and compares, for gold passages in
the PPR top-20, how many are touched by a loose filtered fact vs by a chain. Focus: golds the plain config drops from the top-5
(read from outputs/<dataset>/e0_oracle_<part>.json, run reproduce/e0_oracle.py first).

Usage: .venv/bin/python reproduce/chain_diagnosis.py <dataset> [dev|test]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402

dataset = sys.argv[1]
part = sys.argv[2] if len(sys.argv) > 2 else "dev"
sys.argv = [sys.argv[0], "--dataset", dataset, "--qa_llm_name", "gpt-6-luna", "--part", part]
args = runner.parse_args()
save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
config = runner.build_config(args, save_dir)
config.rerank_model_name, config.rerank_pool, config.rerank_weight, config.rerank_link_weight = "BAAI/bge-reranker-v2-m3", 20, 0.0, 2.0
config.rerank_chain_beam, config.rerank_chain_depth, config.rerank_chain_n = 4, 3, 1
e0 = json.load(open(Path(save_dir) / f"e0_oracle_{part}.json"))["per_query"]
mapped, example = [], {}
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
    original = rag.build_chains

    def spy(facts, qfs):
        chains = original(facts, qfs)
        index = rag.fact_graph()[3]
        mapped.append((len(facts), sum(tuple(x.lower() for x in f) in index for f in facts)))
        if not example and any(len(c[1]) > 1 for c in chains):
            texts = rag.fact_graph()[2]
            example["facts"] = [" ".join(f) for f in facts]
            example["chains"] = [(round(c[0], 3), " -> ".join(texts[i] for i in c[1])) for c in sorted(chains, key=lambda c: -c[0])[:5]]
        return chains

    rag.build_chains = spy
    sols = rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)
    text2id = {rag.chunk_embedding_store.get_row(k)["content"]: i for i, k in enumerate(rag.passage_node_keys)}
    trace = rag.link_trace

print(f"filtered facts found in the fact index: {sum(m for _, m in mapped)}/{sum(n for n, _ in mapped)}")
print("example:", json.dumps(example, ensure_ascii=False, indent=1))
for group, keep in [("all", lambda i: True), ("3+4-hop", lambda i: i.startswith(("3hop", "4hop")))]:
    loose = chain = n = 0
    drop = drop_loose = drop_chain = 0
    r5_chain, r5_plain = [], []
    for s, q, golds, sol in zip(samples, queries, gold_docs, sols):
        if not keep(s["id"]) or s["id"] not in e0 or "plain" not in e0[s["id"]]:
            continue
        plain = e0[s["id"]]["plain"]
        r5_plain.append(len(plain["top5"]) / len(golds))
        r5_chain.append(sum(g in sol.docs[:5] for g in golds) / len(golds))
        for g in golds:
            d = text2id[g]
            if (q, d) not in trace:  # gold outside the pool
                continue
            n_loose, n_chain = trace[(q, d)]
            n += 1
            loose += n_loose > 0
            chain += n_chain > 0
            if plain["ppr_rank"][str(d)] <= 20 and d not in plain["top5"]:
                drop += 1
                drop_loose += n_loose > 0
                drop_chain += n_chain > 0
    print(f"{group}: golds in pool {n}: touched by loose facts {loose}, by chains {chain} | "
          f"golds dropped by the plain config {drop}: loose {drop_loose}, chain {drop_chain} | "
          f"R@5 plain {100 * np.mean(r5_plain):.1f} -> chains {100 * np.mean(r5_chain):.1f} (n={len(r5_plain)})")
