"""Which gold passages have a graph link (a filtered fact sharing an entity with them) in the PPR top-20? ($0, filter replies cached)

Usage: .venv/bin/python reproduce/link_diagnosis.py 2wikimultihopqa [dev|test]   -> outputs/<dataset>/link_diagnosis_<part>.json
"""
import json
import sys
from pathlib import Path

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
config.rerank_model_name, config.rerank_pool, config.rerank_weight = "BAAI/bge-reranker-v2-m3", 20, 2.0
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
    original = rag.rerank_passages

    def spy(query, sorted_doc_ids, top_k_facts=None):
        captured[query] = (sorted_doc_ids[:20].tolist(), [list(f) for f in (top_k_facts or [])])
        return original(query, sorted_doc_ids, top_k_facts)

    rag.rerank_passages = spy
    rag.retrieve(queries, num_to_retrieve=config.retrieval_top_k)
    rag.entities_of_passages(__import__("numpy").asarray([], dtype=int))
    text2id = {rag.chunk_embedding_store.get_row(k)["content"]: i for i, k in enumerate(rag.passage_node_keys)}
    out = {}
    for sample, query, golds in zip(samples, queries, gold_docs):
        pool, facts = captured.get(query, ([], []))  # dense fallback (no filtered facts): reranker is never called
        fact_keys = [{compute_mdhash_id(content=f[0].lower(), prefix="entity-"), compute_mdhash_id(content=f[2].lower(), prefix="entity-")} for f in facts]
        linked = {d: sum(bool(k & rag._chunk_entities.get(rag.passage_node_keys[d], set())) for k in fact_keys) for d in pool}
        out[sample["id"]] = {"pool": pool, "n_facts": len(facts), "linked_counts": linked, "gold_ids": [text2id[g] for g in golds]}
path = Path(save_dir) / f"link_diagnosis_{part}.json"
json.dump(out, open(path, "w"))
print("saved", path, len(out))
