"""Count dev questions whose triple-filter reply is NOT in the LLM cache (no LLM call is paid: misses return an empty reply).

Usage: .venv/bin/python reproduce/check_filter_cache.py <dataset> <llm_name> [part] [extra main.py args...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402

dataset, llm, part, extra = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "dev"), sys.argv[4:]
sys.argv = [sys.argv[0], "--dataset", dataset, "--qa_llm_name", llm, "--part", part, *extra]
args = runner.parse_args()
save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
config = runner.build_config(args, save_dir)
miss = []
with HippoRAG(global_config=config) as rag:
    rag.index(docs)
    runner.setup_online(rag, args, config)
    cached = rag.rerank_filter.llm_infer_fn

    def probe(*a, **k):
        try:
            reply = cached(*a, **k)
        except Exception:
            miss.append(1)
            raise
        if not reply[2]:
            miss.append(1)
            raise RuntimeError("cache miss")
        return reply

    rag.rerank_filter.llm_infer_fn = probe
    for q in queries:
        try:
            rag.retrieve([q], num_to_retrieve=5)
        except Exception:  # a miss reaches the unconfigured endpoint and is rejected: nothing is paid
            pass
print(f"{dataset} {llm} {part}: {len(queries)} questions, {len(miss)} filter cache misses")
