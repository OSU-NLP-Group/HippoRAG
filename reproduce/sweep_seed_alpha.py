"""Sweep seed balance alpha (passage share of the PPR reset mass) with retrieval only: no QA, no paid LLM calls.

Fact filtering runs once per question from the LLM cache (aborts on a cache miss); only PPR is rerun per alpha.
Usage: .venv/bin/python reproduce/sweep_seed_alpha.py --qa_llm_name gpt-6-luna [--part dev] [--alphas 0,0.1,...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from reproduce.analyze_runs import paired_bootstrap, recall_at  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402


def main():
    own = argparse.ArgumentParser()
    own.add_argument("--part", default="dev")
    own.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,1")
    own.add_argument("--base", default="outputs/musique/per_question_hipporag_gpt-6-luna.jsonl")
    sweep_args, rest = own.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    args = runner.parse_args()
    alphas = [None] + [float(a) for a in sweep_args.alphas.split(",")]

    save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
    ids = set(json.load(open(runner.PROJECT_ROOT / "reproduce" / "dataset" / f"{args.dataset}_split.json"))[sweep_args.part])
    picked = [i for i, s in enumerate(samples) if s["id"] in ids]
    base = {row["id"]: row for row in map(json.loads, open(sweep_args.base))}
    config = runner.build_config(args, save_dir)

    passage_share = []
    raw_mix = HippoRAG.mix_seed_weights

    def recording_mix(phrase, passage, alpha):
        if alpha is None:
            passage_share.append(passage.sum() / (phrase.sum() + passage.sum()))
        return raw_mix(phrase, passage, alpha)

    HippoRAG.mix_seed_weights = staticmethod(recording_mix)

    with HippoRAG(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, args, config)
        cached_infer = rag.rerank_filter.llm_infer_fn

        def cache_only(*a, **k):
            reply = cached_infer(*a, **k)
            if not reply[2]:
                raise RuntimeError("Filter LLM cache miss: this sweep must not pay for calls")
            return reply

        rag.rerank_filter.llm_infer_fn = cache_only
        rag.get_query_embeddings([queries[i] for i in picked])

        ranks = {alpha: {} for alpha in alphas}
        for i in picked:
            query, sid = queries[i], samples[i]["id"]
            fact_scores = rag.get_fact_scores(query)
            fact_idx, facts, _ = rag.rerank_facts(query, fact_scores)
            for alpha in alphas:
                rag.global_config.seed_balance_alpha = alpha
                if facts:
                    doc_ids, doc_scores = rag.graph_search_with_fact_entities(query, config.linking_top_k, fact_scores, facts, fact_idx,
                                                                              config.passage_node_weight)
                else:
                    doc_ids, doc_scores = rag.dense_passage_retrieval(query)
                top = rag._build_retrieval_result(query, doc_ids, doc_scores, config.retrieval_top_k).docs
                ranks[alpha][sid] = [top.index(d) + 1 if d in top else None for d in gold_docs[i]]

    mismatch = [sid for sid, r in ranks[None].items() if r != base[sid]["gold_ranks"]]
    print(f"alpha=None reproduces baseline gold_ranks: {len(ranks[None]) - len(mismatch)}/{len(ranks[None])}")
    share = np.asarray(passage_share)
    print(f"baseline passage share of reset mass: median {np.median(share):.4f}, min {share.min():.4f}, max {share.max():.4f}")

    groups = {"all": sorted(ids), **{f"{h}-hop": sorted(i for i in ids if i.startswith(f"{h}hop")) for h in (2, 3, 4)}}
    groups["3+4-hop"] = groups["3-hop"] + groups["4-hop"]
    print(f"\n{'alpha':>6} | " + " | ".join(f"{g:>17}" for g in groups) + "   (R@5, delta vs baseline, p)")
    for alpha in alphas:
        cells = []
        for g, gids in groups.items():
            r5 = [recall_at({"gold_ranks": ranks[alpha][i]}, 5) for i in gids]
            delta, p = paired_bootstrap([r - recall_at({"gold_ranks": ranks[None][i]}, 5) for r, i in zip(r5, gids)])
            cells.append(f"{100 * np.mean(r5):5.1f} {100 * delta:+5.1f} {p:.2f}")
        print(f"{'base' if alpha is None else alpha:>6} | " + " | ".join(cells))

    out = Path(save_dir) / f"sweep_seed_alpha_{sweep_args.part}.json"
    json.dump({str(alpha): r for alpha, r in ranks.items()}, open(out, "w"))
    print(f"\ngold ranks per alpha: {out}")


if __name__ == "__main__":
    main()
