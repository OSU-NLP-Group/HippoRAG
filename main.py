import argparse
import json
import logging
import os
import pickle
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import List

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.hipporag.HippoRAG import HippoRAG
from src.hipporag.StandardRAG import StandardRAG
from src.hipporag.llm import _get_llm_class
from src.hipporag.llm.gateways import find_gateway
from src.hipporag.evaluation.qa_eval import QAExactMatch, QAF1Score
from src.hipporag.utils.config_utils import BaseConfig
from src.hipporag.utils.misc_utils import string_to_bool

PROJECT_ROOT = Path(__file__).resolve().parent


def get_gold_docs(samples: List, dataset_name: str = None) -> List:
    gold_docs = []
    for sample in samples:
        if "supporting_facts" in sample:
            gold_titles = {item[0] for item in sample["supporting_facts"]}
            supporting_contexts = [item for item in sample["context"] if item[0] in gold_titles]
            separator = "" if (dataset_name or "").startswith("hotpotqa") else " "
            gold_doc = [item[0] + "\n" + separator.join(item[1]) for item in supporting_contexts]
        elif "contexts" in sample:
            gold_doc = [item["title"] + "\n" + item["text"] for item in sample["contexts"] if item["is_supporting"]]
        else:
            if "paragraphs" not in sample:
                raise ValueError("Each sample needs supporting_facts, contexts, or paragraphs for retrieval evaluation")
            paragraphs = [item for item in sample["paragraphs"] if item.get("is_supporting", True)]
            gold_doc = [item["title"] + "\n" + (item["text"] if "text" in item else item["paragraph_text"]) for item in paragraphs]
        gold_docs.append(list(dict.fromkeys(gold_doc)))
    return gold_docs


def get_gold_answers(samples):
    gold_answers = []
    for sample in samples:
        if "answer" in sample or "gold_ans" in sample:
            gold_answer = sample.get("answer", sample.get("gold_ans"))
        elif "reference" in sample:
            gold_answer = sample["reference"]
        elif "obj" in sample:
            gold_answer = [sample["obj"], sample["o_wiki_title"]]
            for field in ("possible_answers", "o_aliases"):
                value = sample.get(field, [])
                gold_answer.extend(value if isinstance(value, list) else [value])
        else:
            raise ValueError("Each query sample must contain an answer field")
        if gold_answer is None:
            raise ValueError("Answer fields must not be null")
        answers = [gold_answer] if isinstance(gold_answer, str) else list(gold_answer)
        answers.extend(sample.get("answer_aliases", []))
        gold_answers.append(list(dict.fromkeys(answers)))
    return gold_answers


def adopt_legacy_openie(config: BaseConfig) -> None:
    """Stamp a legacy OpenIE file (no provenance) with the current config so HippoRAG reuses it instead of refusing it."""
    legacy_path = os.path.join(config.save_dir, f"openie_results_ner_{config.llm_name.replace('/', '_')}.json")
    working_dir = os.path.join(config.save_dir, f"{config.llm_name.replace('/', '_')}_{config.embedding_model_name.replace('/', '_')}")
    state_path = os.path.join(working_dir, "openie_state.json")
    if os.path.isfile(state_path):
        return
    with open(legacy_path, encoding="utf-8") as file:
        legacy = json.load(file)
    if "provenance" in legacy:
        raise ValueError(f"{legacy_path} already has provenance; drop --adopt_legacy_openie")
    # Provenance needs a live instance; build it in a scratch dir that has no legacy file to trip validation.
    with tempfile.TemporaryDirectory() as scratch, HippoRAG(global_config=replace(config, save_dir=scratch)) as probe:
        provenance = probe._current_openie_provenance()
    os.makedirs(working_dir, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as file:
        json.dump({**legacy, "provenance": provenance}, file)
    logging.warning("Adopted legacy OpenIE %s as %s", legacy_path, state_path)


def parse_args():
    parser = argparse.ArgumentParser(description="HippoRAG retrieval and QA experiments")
    parser.add_argument("--dataset", default="musique", help="Dataset name under reproduce/dataset")
    parser.add_argument("--rag_type", choices=["hipporag", "standard"], default="hipporag", help="Retrieval method; standard reproduces the DPR-style dense baseline")
    parser.add_argument("--llm_base_url", help="OpenAI-compatible LLM base URL; defaults to the gateway's URL for prefixed names (google/, deepseek/, ...) and to OpenAI otherwise")
    parser.add_argument("--llm_api_key_env", help="Env var holding the LLM key(s); comma-separated keys rotate")
    parser.add_argument("--embedding_base_url", help="OpenAI-compatible embedding base URL")
    parser.add_argument("--embedding_api_key_env", help="Env var holding the embedding key(s); comma-separated keys rotate")
    parser.add_argument("--llm_name", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument("--qa_max_new_tokens", type=int, help="Output cap of the online LLM (needed for models with hidden reasoning tokens that are not gpt-5/6/o-series, e.g. deepseek-v4.1: 8192)")
    parser.add_argument("--qa_llm_base_url", help="Base URL of the online LLM only (--llm_base_url would also change the OpenIE identity of the index)")
    parser.add_argument("--qa_llm_api_key_env", help="Env var holding the key(s) of the online LLM only")
    parser.add_argument("--qa_llm_name", help="LLM for the online phase (triple filter and QA); --llm_name stays the OpenIE/index identity")
    parser.add_argument("--embedding_name", default="text-embedding-3-large", help="Embedding model name")
    parser.add_argument("--embedding_provider", choices=["openai", "transformers", "vllm", "gritlm", "nvembed", "contriever", "cohere"], help="Explicit embedding provider; otherwise inferred from the model name")
    parser.add_argument("--azure_endpoint", help="Azure OpenAI resource endpoint")
    parser.add_argument("--azure_api_version", help="Azure OpenAI API version for chat completions")
    parser.add_argument("--azure_chat_deployment", help="Azure OpenAI chat deployment name; defaults to --llm_name")
    parser.add_argument("--azure_embedding_endpoint", help="Azure OpenAI resource endpoint for embeddings")
    parser.add_argument("--azure_embedding_api_version", help="Azure OpenAI embeddings API version; defaults to --azure_api_version")
    parser.add_argument("--azure_embedding_deployment", help="Azure OpenAI embedding deployment name; defaults to --embedding_name")
    parser.add_argument("--embedding_batch_size", type=int, default=100, help="Embedding batch size")
    parser.add_argument("--force_index_from_scratch", default="false", help="Rebuild graph state while reusing compatible stored embeddings/OpenIE")
    parser.add_argument("--force_openie_from_scratch", default="false", help="Regenerate OpenIE only in a fresh/empty index directory")
    parser.add_argument("--openie_mode", choices=["online", "offline", "Transformers-offline"], default="online", help="OpenIE execution mode")
    parser.add_argument("--index_only", default="false", help="Only build the index (embeddings, OpenIE, graph); skip retrieval and QA")
    parser.add_argument("--adopt_legacy_openie", default="false", help="Reuse a shipped openie_results_ner_<llm>.json that predates provenance tracking")
    parser.add_argument("--seed_balance_alpha", type=float, help="Passage share of the PPR reset mass (each seed type normalized first); default keeps the raw sum")
    parser.add_argument("--rerank_model_name", help="Cross-encoder reranking the top --rerank_pool PPR passages (e.g. BAAI/bge-reranker-v2-m3)")
    parser.add_argument("--rerank_pool", type=int, default=20, help="PPR passages scored by the cross-encoder")
    parser.add_argument("--rerank_weight", type=float, default=1.0, help="RRF weight of the cross-encoder rank")
    parser.add_argument("--rerank_link_weight", type=float, default=0.0, help="RRF weight of the link-aware cross-encoder rank (question + linked filtered facts); 0 disables")
    parser.add_argument("--rerank_link_facts", type=int, default=3, help="At most this many linked filtered facts per candidate")
    parser.add_argument("--rerank_link_control", choices=["", "random", "query", "boost"], default="", help="Ablation: random facts, the same facts for every candidate, or a link boost without the cross-encoder")
    parser.add_argument("--rerank_link_scale", choices=["", "fill", "max"], default="", help="Unlinked candidates: score with the first filtered facts too (fill), or take max(linked, plain) (max)")
    parser.add_argument("--fact_filter", choices=["llm", "none", "ce"], default="llm", help="C1: llm filter (default), none (dense top facts), or ce (cross-encoder keeps 3 of the top-20 dense facts)")
    parser.add_argument("--empty_filter_facts", type=int, default=0, help="M2: top unfiltered facts used when the filter keeps none; 0 keeps the dense fallback")
    parser.add_argument("--rerank_chain_beam", type=int, default=0, help="Evidence-chain beam width (M3/M4); 0 disables")
    parser.add_argument("--rerank_chain_depth", type=int, default=3, help="Maximum facts per chain")
    parser.add_argument("--rerank_chain_n", type=int, default=1, help="Chains per candidate")
    parser.add_argument("--damping", type=float, default=0.5, help="PPR damping factor")
    parser.add_argument("--ppr_edge_beta", type=float, default=0.0, help="Scale fact edges by (0.05 + query-fact score)^beta per query; 0 disables")
    parser.add_argument("--qa_top_k", type=int, default=5, help="Passages given to the reader")
    parser.add_argument("--qa_prompt", default="", help="QA prompt variant: rag_qa_<dataset>_<value> (e.g. short)")
    parser.add_argument("--select_llm", choices=["qa", "index"], default="qa", help="LLM of the --select_top call: the online --qa_llm_name or the --llm_name (temperature 0)")
    parser.add_argument("--select_with_facts", action="store_true", help="M5: show the filtered triples to the --select_top call")
    parser.add_argument("--select_top", type=int, default=0, help="One LLM call picks --qa_top_k passages from the top --select_top reranked (<= --rerank_pool)")
    parser.add_argument("--part", choices=["dev", "test"], help="Only run the questions of this part of <dataset>_split.json")
    parser.add_argument("--tag", default="", help="Suffix for the per-question file so variants do not overwrite the baseline")
    parser.add_argument("--save_dir", default="outputs", help="Output directory prefix; custom values retain the legacy _<dataset> suffix")
    return parser.parse_args()


def load_dataset(args):
    if Path(args.dataset).name != args.dataset:
        raise ValueError("dataset must be a name, not a path")
    save_dir = str(PROJECT_ROOT / "outputs" / args.dataset) if args.save_dir == "outputs" else f"{args.save_dir}_{args.dataset}"
    dataset_dir = PROJECT_ROOT / "reproduce" / "dataset"
    with open(dataset_dir / f"{args.dataset}_corpus.json", encoding="utf-8") as file:
        corpus = json.load(file)
    with open(dataset_dir / f"{args.dataset}.json", encoding="utf-8") as file:
        samples = json.load(file)
    if args.part:
        with open(dataset_dir / f"{args.dataset}_split.json", encoding="utf-8") as file:
            part_ids = set(json.load(file)[args.part])
        samples = [sample for sample in samples if sample["id"] in part_ids]

    docs = [f"{doc['title']}\n{doc['text']}" for doc in corpus]
    queries = [sample["question"] for sample in samples]
    gold_answers = get_gold_answers(samples)
    try:
        gold_docs = get_gold_docs(samples, args.dataset)
    except (ValueError, KeyError):
        logging.warning("Retrieval evaluation is disabled because supporting documents are unavailable")
        gold_docs = None
    return save_dir, docs, samples, queries, gold_docs, gold_answers


def build_config(args, save_dir) -> BaseConfig:
    return BaseConfig(
        save_dir=save_dir,
        llm_base_url=args.llm_base_url or (None if find_gateway(args.llm_name) else "https://api.openai.com/v1"),
        llm_api_key_env=args.llm_api_key_env,
        embedding_base_url=args.embedding_base_url,
        embedding_api_key_env=args.embedding_api_key_env,
        llm_name=args.llm_name,
        azure_endpoint=args.azure_endpoint,
        azure_api_version=args.azure_api_version,
        azure_chat_deployment=args.azure_chat_deployment,
        azure_embedding_endpoint=args.azure_embedding_endpoint,
        azure_embedding_api_version=args.azure_embedding_api_version,
        azure_embedding_deployment=args.azure_embedding_deployment,
        dataset=args.dataset,
        embedding_model_name=args.embedding_name,
        embedding_provider=args.embedding_provider,
        force_index_from_scratch=string_to_bool(args.force_index_from_scratch),
        force_openie_from_scratch=string_to_bool(args.force_openie_from_scratch),
        rerank_dspy_file_path=str(PROJECT_ROOT / "src" / "hipporag" / "prompts" / "dspy_prompts" / "filter_llama3.3-70B-Instruct.json"),
        retrieval_top_k=200,
        linking_top_k=5,
        qa_top_k=args.qa_top_k,
        qa_prompt=args.qa_prompt,
        select_top=args.select_top,
        select_llm=args.select_llm,
        select_with_facts=args.select_with_facts,
        embedding_batch_size=args.embedding_batch_size,
        openie_mode=args.openie_mode,
        seed_balance_alpha=args.seed_balance_alpha,
        rerank_model_name=args.rerank_model_name,
        rerank_pool=args.rerank_pool,
        rerank_weight=args.rerank_weight,
        rerank_link_weight=args.rerank_link_weight,
        rerank_link_facts=args.rerank_link_facts,
        rerank_link_control=args.rerank_link_control,
        rerank_link_scale=args.rerank_link_scale,
        empty_filter_facts=args.empty_filter_facts,
        fact_filter=args.fact_filter,
        rerank_chain_beam=args.rerank_chain_beam,
        rerank_chain_depth=args.rerank_chain_depth,
        rerank_chain_n=args.rerank_chain_n,
        damping=args.damping,
        ppr_edge_beta=args.ppr_edge_beta,
    )


def setup_online(rag, args, config) -> Path:
    """Switch the online LLM (--qa_llm_name) and reuse saved query embeddings."""
    if args.qa_llm_name:
        # The index (dirs, OpenIE provenance) stays keyed to --llm_name; only the online calls switch model.
        # Reasoning models (gpt-5.x, gpt-6.x, o-series) reject temperature=0, so let the API use its default.
        reasoning = args.qa_llm_name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        # Hidden reasoning tokens count against the output budget; 512/2048 left some replies empty.
        online_llm = _get_llm_class(replace(config, llm_name=args.qa_llm_name, llm_base_url=args.qa_llm_base_url or config.llm_base_url,
                                            llm_api_key_env=args.qa_llm_api_key_env or config.llm_api_key_env, temperature=None if reasoning else config.temperature,
                                            max_new_tokens=args.qa_max_new_tokens or (8192 if reasoning else config.max_new_tokens)))
        strict_infer = online_llm.infer

        def tolerant_infer(*infer_args, **infer_kwargs):
            # One empty reply should score 0, not abort a 1000-question run.
            try:
                return strict_infer(*infer_args, **infer_kwargs)
            except ValueError as exc:
                logging.warning("Empty LLM reply treated as no answer: %s", exc)
                return "", {"error": str(exc)}, False

        online_llm.infer = tolerant_infer
        if args.rag_type == "hipporag":
            rag.qa_llm = online_llm
            rag.rerank_filter.llm_infer_fn = online_llm.infer
            if reasoning or args.qa_max_new_tokens:
                rag.rerank_filter.default_gen_kwargs = {"max_new_tokens": 4096}
        else:
            rag.llm_model = online_llm
    # Reuse saved query embeddings so retrieval is identical across runs and variants (the API is not bit-stable).
    qemb_path = PROJECT_ROOT / "outputs" / "query_embeddings" / f"{args.dataset}_{config.embedding_model_name.replace('/', '_')}.pkl"
    if not rag.ready_to_retrieve:
        rag.prepare_retrieval_objects()
    if qemb_path.exists():
        with open(qemb_path, "rb") as file:
            saved = pickle.load(file)
        for kind in rag.query_to_embedding:
            rag.query_to_embedding[kind].update(saved.get(kind, {}))
    return qemb_path


def main():
    args = parse_args()
    save_dir, docs, samples, queries, gold_docs, gold_answers = load_dataset(args)
    config = build_config(args, save_dir)
    logging.basicConfig(level=logging.INFO)
    rag_class = HippoRAG if args.rag_type == "hipporag" else StandardRAG
    if string_to_bool(args.adopt_legacy_openie):
        adopt_legacy_openie(config)
    with rag_class(global_config=config) as rag:
        rag.index(docs)
        if string_to_bool(args.index_only):
            return
        qemb_path = setup_online(rag, args, config)
        solutions, responses, metadata, *_ = rag.rag_qa(queries=queries, gold_docs=gold_docs, gold_answers=gold_answers)
        qemb_path.parent.mkdir(parents=True, exist_ok=True)
        saved = pickle.load(open(qemb_path, "rb")) if qemb_path.exists() else {}
        with open(qemb_path, "wb") as file:
            pickle.dump({kind: {**saved.get(kind, {}), **rag.query_to_embedding[kind]} for kind in set(saved) | set(rag.query_to_embedding)}, file)
        write_per_question(config.save_dir, args, samples, solutions, responses, metadata)


def write_per_question(save_dir, args, samples, solutions, responses, metadata) -> None:
    """One JSONL row per question so runs can be split by hop/dev-test and compared pairwise."""
    answers = [solution.answer or "" for solution in solutions]
    golds = [solution.gold_answers or [] for solution in solutions]
    _, em_rows = QAExactMatch().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
    _, f1_rows = QAF1Score().calculate_metric_scores(gold_answers=golds, predicted_answers=answers)
    llm = (args.qa_llm_name or args.llm_name).replace("/", "_")
    path = os.path.join(save_dir, f"per_question_{args.rag_type}_{llm}{args.tag}.jsonl")
    fallbacks = 0
    with open(path, "w", encoding="utf-8") as file:
        for idx, (sample, solution) in enumerate(zip(samples, solutions)):
            gold_docs = solution.gold_docs or []
            seeds = solution.graph_seeds if args.rag_type == "hipporag" else None
            fallbacks += seeds == []
            file.write(json.dumps({
                "id": sample.get("id", sample.get("_id", idx)),
                "question": solution.question,
                "answer": solution.answer,
                "gold_answers": solution.gold_answers,
                "em": em_rows[idx]["ExactMatch"],
                "f1": f1_rows[idx]["F1"],
                # 1-based rank of each gold passage in the retrieved list (None = not in top retrieval_top_k).
                "gold_ranks": [solution.docs.index(doc) + 1 if doc in solution.docs else None for doc in gold_docs],
                "dense_fallback": seeds == [] if seeds is not None else None,
                "filtered_facts": [list(fact) for fact in seeds] if seeds else seeds,
                "qa_reply": responses[idx],
                "qa_metadata": metadata[idx],
            }, ensure_ascii=False, default=str) + "\n")
    logging.info("Per-question results: %s", path)
    if args.rag_type == "hipporag":
        logging.info("Dense fallback (empty triple filter): %d/%d questions", fallbacks, len(solutions))


if __name__ == "__main__":
    main()
