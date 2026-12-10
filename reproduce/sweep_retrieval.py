"""Grid-sweep retrieval config fields on a split with retrieval only: no QA, no paid LLM calls.

The triple filter is served from the LLM cache (aborts on a cache miss); each grid point reruns rag.retrieve().
Usage: .venv/bin/python reproduce/sweep_retrieval.py --qa_llm_name gpt-6-luna --grid damping=0.3,0.5,0.7 [--grid field=v1,v2 ...]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from reproduce.analyze_runs import paired_bootstrap, recall_at  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402
from src.hipporag.StandardRAG import StandardRAG  # noqa: E402


def main():
    own = argparse.ArgumentParser()
    own.add_argument("--part", default="dev")
    own.add_argument("--grid", action="append", required=True, help="field=v1,v2 (BaseConfig field, values parsed as float/int)")
    own.add_argument("--base", default="outputs/musique/per_question_hipporag_gpt-6-luna.jsonl")
    own.add_argument("--limit", type=int, help="Only the first N questions of the part (pilot runs)")
    own.add_argument("--allow_llm", action="store_true", help="Let the triple filter call the LLM on cache misses (costs money); default aborts")
    own.add_argument("--name", required=True, help="output file stem under save_dir")
    sweep_args, rest = own.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    args = runner.parse_args()
    fields = {f: [json.loads(v) for v in vals.split(",")] for f, vals in (g.split("=", 1) for g in sweep_args.grid)}
    points = [None] + [dict(zip(fields, combo)) for combo in itertools.product(*fields.values())]

    save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
    ids = set(json.load(open(runner.PROJECT_ROOT / "reproduce" / "dataset" / f"{args.dataset}_split.json"))[sweep_args.part])
    picked = [i for i, s in enumerate(samples) if s["id"] in ids][:sweep_args.limit]
    ids = {samples[i]["id"] for i in picked}
    base = {row["id"]: row for row in map(json.loads, open(sweep_args.base))} if Path(sweep_args.base).exists() else {}  # no stored run: skip the reproduction check
    config = runner.build_config(args, save_dir)
    defaults = {f: getattr(config, f) for f in fields}

    ranks = {}
    with (HippoRAG if args.rag_type == "hipporag" else StandardRAG)(global_config=config) as rag:
        rag.index(docs)
        runner.setup_online(rag, args, config)
        if args.rag_type == "hipporag" and not sweep_args.allow_llm:
            cached_infer = rag.rerank_filter.llm_infer_fn

            def cache_only(*a, **k):
                reply = cached_infer(*a, **k)
                if not reply[2]:
                    raise RuntimeError("Filter LLM cache miss: this sweep must not pay for calls")
                return reply

            rag.rerank_filter.llm_infer_fn = cache_only
        for point in points:
            for field, value in (point or defaults).items():
                setattr(rag.global_config, field, value)
            solutions = rag.retrieve([queries[i] for i in picked], num_to_retrieve=config.retrieval_top_k)
            label = "base" if point is None else " ".join(f"{k}={v}" for k, v in point.items())
            print(f"{label}: selector tokens in/out so far {getattr(rag, 'select_usage', [0, 0])}", flush=True)
            ranks[label] = {samples[i]["id"]: [s.docs.index(d) + 1 if d in s.docs else None for d in gold_docs[i]]
                            for i, s in zip(picked, solutions)}

    mismatch = [sid for sid, r in ranks["base"].items() if sid in base and r != base[sid]["gold_ranks"]]
    print(f"base reproduces stored gold_ranks: {sum(sid in base for sid in ranks['base']) - len(mismatch)}/{sum(sid in base for sid in ranks['base'])}")
    groups = {"all": sorted(ids), **{f"{h}-hop": sorted(i for i in ids if i.startswith(f"{h}hop")) for h in (2, 3, 4)}}
    groups["3+4-hop"] = groups["3-hop"] + groups["4-hop"]
    groups = {name: gids for name, gids in groups.items() if gids}  # 2Wiki has no 3-hop group
    width = max(map(len, ranks))
    print(f"\n{'':<{width}} | " + " | ".join(f"{g:>17}" for g in groups) + "   (R@5, delta vs base, p)")
    for label, r in ranks.items():
        cells = []
        for gids in groups.values():
            r5 = [recall_at({"gold_ranks": r[i]}, 5) for i in gids]
            delta, p = paired_bootstrap([x - recall_at({"gold_ranks": ranks["base"][i]}, 5) for x, i in zip(r5, gids)])
            cells.append(f"{100 * np.mean(r5):5.1f} {100 * delta:+5.1f} {p:.2f}")
        print(f"{label:<{width}} | " + " | ".join(cells))

    out = Path(save_dir) / f"sweep_{sweep_args.name}_{sweep_args.part}.json"
    json.dump(ranks, open(out, "w"))
    print(f"\ngold ranks per grid point: {out}")


if __name__ == "__main__":
    main()
