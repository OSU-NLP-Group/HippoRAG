"""Dump the PPR scores of the top-30 passages per dev question ($0: filter replies come from the LLM cache).

Usage: .venv/bin/python reproduce/dump_ppr_scores.py <dataset>   -> outputs/<dataset>/ppr_scores_dev.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as runner  # noqa: E402
from src.hipporag.HippoRAG import HippoRAG  # noqa: E402

dataset = sys.argv[1]
sys.argv = [sys.argv[0], "--dataset", dataset, "--qa_llm_name", "gpt-6-luna", "--part", "dev"]
args = runner.parse_args()
save_dir, docs, samples, queries, gold_docs, _ = runner.load_dataset(args)
config = runner.build_config(args, save_dir)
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
    sols = rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)
out = {s["id"]: [float(x) for x in sol.doc_scores[:30]] for s, sol in zip(samples, sols)}
path = Path(save_dir) / "ppr_scores_dev.json"
json.dump(out, open(path, "w"))
print("saved", path, len(out))
