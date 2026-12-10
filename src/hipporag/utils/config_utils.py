import os
from dataclasses import dataclass, field
from typing import (
    Literal,
    Union,
    Optional
)

from .logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BaseConfig:
    """One and only configuration."""
    # LLM specific attributes 
    llm_name: str = field(
        default="gpt-4o-mini",
        metadata={"help": "Class name indicating which LLM model to use."}
    )
    llm_base_url: str = field(
        default=None,
        metadata={"help": "Base URL for the LLM model, if none, means using OPENAI service."}
    )
    embedding_base_url: str = field(
        default=None,
        metadata={"help": "Base URL for an OpenAI compatible embedding model, if none, means using OPENAI service."}
    )
    azure_endpoint: str = field(
        default=None,
        metadata={"help": "Azure OpenAI resource endpoint. Legacy full chat-completions URLs are accepted with a warning."}
    )
    azure_embedding_endpoint: str = field(
        default=None,
        metadata={"help": "Azure OpenAI resource endpoint for embeddings. Legacy full embedding URLs are accepted with a warning."}
    )
    max_new_tokens: Union[None, int] = field(
        default=2048,
        metadata={"help": "Max new tokens to generate in each inference."}
    )
    num_gen_choices: int = field(
        default=1,
        metadata={"help": "How many chat completion choices to generate for each input message."}
    )
    seed: Union[None, int] = field(
        default=None,
        metadata={"help": "Random seed."}
    )
    temperature: Optional[float] = field(
        default=0,
        metadata={"help": "Temperature for sampling. Set to None for models or endpoints that do not accept it."}
    )
    response_format: Union[dict, None] = field(
        default=None,
        metadata={"help": "Optional Chat Completions response_format used for OpenIE requests. Direct LLM calls can override it per request."}
    )
    bedrock_mantle_auth: Literal["api_key", "aws_credentials"] = field(
        default="api_key",
        metadata={"help": "Authentication method for the Amazon Bedrock Mantle endpoint."}
    )
    bedrock_aws_profile: Optional[str] = field(
        default=None,
        metadata={"help": "AWS profile used when Bedrock Mantle authentication is aws_credentials."}
    )
    bedrock_region: Optional[str] = field(
        default=None,
        metadata={"help": "AWS region used to sign Bedrock Mantle requests."}
    )
    
    ## LLM specific attributes -> Async hyperparameters
    max_retry_attempts: int = field(
        default=5,
        metadata={"help": "Retries after the initial SDK request; total HTTP attempts can be this value plus one."}
    )
    # Storage specific attributes
    force_openie_from_scratch: bool = field(
        default=False,
        metadata={"help": "If set to True, ignores existing OpenIE state. For an already-derived index, use a fresh save_dir so graph/entity/fact state cannot become stale."}
    )

    # Storage specific attributes 
    force_index_from_scratch: bool = field(
        default=False,
        metadata={"help": "If set to True, rebuilds graph state while reusing compatible embedding/OpenIE stores. Use a fresh save_dir for a full storage rebuild."}
    )
    rerank_dspy_file_path: str = field(
        default=None,
        metadata={"help": "Path to the rerank dspy file."}
    )
    passage_node_weight: float = field(
        default=0.05,
        metadata={"help": "Multiplicative factor that modified the passage node weights in PPR."}
    )
    seed_balance_alpha: Optional[float] = field(
        default=None,
        metadata={"help": "If set, PPR reset = alpha * normalized passage seeds + (1 - alpha) * normalized phrase seeds; None keeps the raw sum (passage_node_weight)."}
    )
    rerank_model_name: Optional[str] = field(
        default=None,
        metadata={"help": "Hugging Face cross-encoder (e.g. BAAI/bge-reranker-v2-m3) that reranks the top rerank_pool PPR passages; None disables it."}
    )
    rerank_pool: int = field(
        default=20,
        metadata={"help": "Number of top PPR passages scored by the cross-encoder."}
    )
    rerank_weight: float = field(
        default=1.0,
        metadata={"help": "RRF weight of the cross-encoder rank: 1/(60+rank_ppr) + w/(60+rank_ce). 0 keeps PPR order; large w approaches pure cross-encoder order."}
    )
    bm25_top_k: int = field(
        default=0,
        metadata={"help": "Add the top-k BM25 passages to the cross-encoder pool (needs rerank_model_name); 0 disables."}
    )
    bge_top_k: int = field(
        default=0,
        metadata={"help": "Second retriever: BGE dense top-k joins the cross-encoder pool (bge_mode) (needs rerank_model_name); 0 disables."}
    )
    bge_mode: str = field(
        default="pool",
        metadata={"help": "pool: add the BGE top-k passages missing from the PPR top rerank_pool; fuse: choose the rerank_pool passages by RRF of PPR rank and BGE rank (BGE ranks beyond bge_top_k count nothing)."}
    )
    bge_fuse_weight: float = field(
        default=1.0,
        metadata={"help": "fuse mode: RRF weight of the BGE rank against the PPR rank."}
    )
    bge_model_name: str = field(
        default="BAAI/bge-m3",
        metadata={"help": "Hugging Face embedding model of the BGE branch (CLS pooling, normalized)."}
    )
    select_top: int = field(
        default=0,
        metadata={"help": "One LLM call picks qa_top_k passages out of the top-select_top reranked ones (needs rerank_model_name, select_top <= rerank_pool); 0 disables."}
    )
    select_with_facts: bool = field(
        default=False,
        metadata={"help": "M5: the select_top call also sees the filtered triples (graph facts naming the chain's entities)."}
    )
    select_llm: str = field(
        default="qa",
        metadata={"help": "LLM of the select_top call: qa (the online --qa_llm_name) or index (the --llm_name used for OpenIE, temperature 0)."}
    )
    qa_prompt: str = field(
        default="",
        metadata={"help": "Suffix of the QA prompt template: rag_qa_<dataset>_<qa_prompt> (e.g. short); empty keeps rag_qa_<dataset>."}
    )
    rerank_link_weight: float = field(
        default=0.0,
        metadata={"help": "Third RRF term: the cross-encoder also scores each candidate with the question plus the filtered facts that share an entity with it (graph links); 0 disables."}
    )
    rerank_link_facts: int = field(
        default=3,
        metadata={"help": "At most this many linked filtered facts are appended to the question for a candidate."}
    )
    empty_filter_facts: int = field(
        default=0,
        metadata={"help": "M2: when the recognition-memory filter keeps no fact, use this many top unfiltered facts (by query-fact similarity) as seeds and CE facts instead of falling back to dense retrieval; 0 keeps the fallback."}
    )
    fact_filter: str = field(
        default="llm",
        metadata={"help": "C1: who filters the top dense facts. llm = recognition-memory LLM call (HippoRAG 2); none = keep the linking_top_k dense facts (no LLM call); ce = rerank_model_name scores the top-20 dense facts and keeps 3 (no LLM call)."}
    )
    rerank_chain_beam: int = field(
        default=0,
        metadata={"help": "M3/M4: beam width of the evidence-chain search over fact edges; the best chains touching a candidate replace its loose linked facts in the cross-encoder input. 0 disables."}
    )
    rerank_chain_depth: int = field(default=3, metadata={"help": "Maximum number of facts in a chain."})
    rerank_chain_n: int = field(default=1, metadata={"help": "Chains appended to the question per candidate."})
    rerank_link_scale: str = field(
        default="",
        metadata={"help": "How unlinked candidates share a scale with linked ones: 'fill' scores them with the first filtered facts too; 'max' takes max(linked, plain) per candidate; empty keeps the plain score for unlinked candidates."}
    )
    rerank_link_control: str = field(
        default="",
        metadata={"help": "Ablation: 'random' keeps which candidates are linked but replaces their linked facts with random facts from the index; 'query' gives every candidate the same first filtered facts; 'boost' skips the cross-encoder and ranks linked candidates first; empty uses the real linked facts."}
    )
    rerank_bridge_top: int = field(
        default=0,
        metadata={"help": "Also score each candidate with the question extended by each of the top-m reranked passages as bridge (max over m) and add a third RRF term; 0 disables."}
    )
    rerank_bridge_weight: float = field(
        default=1.0,
        metadata={"help": "RRF weight of the bridge-conditioned cross-encoder rank."}
    )
    reseed_top_passages: int = field(
        default=0,
        metadata={"help": "Second PPR pass seeded with entities of the top-m passages of the first pass (rarer entities weigh more); 0 disables."}
    )
    reseed_weight: float = field(
        default=0.5,
        metadata={"help": "Seed mass given to the new entities, as a fraction of the first-pass phrase seed mass."}
    )
    coverage_seed_bonus: float = field(
        default=0.0,
        metadata={"help": "Greedy top-qa_top_k selection from the top coverage_pool PPR passages: bonus per seed entity not yet covered. 0 with coverage_link_bonus 0 keeps PPR order."}
    )
    coverage_link_bonus: float = field(
        default=0.0,
        metadata={"help": "Bonus for a passage sharing a non-seed entity with an already selected passage (a possible next hop)."}
    )
    coverage_pool: int = field(
        default=20,
        metadata={"help": "Number of top PPR passages the coverage selection picks from."}
    )
    save_openie: bool = field(
        default=True,
        metadata={"help": "If set to True, writes an additional human-readable OpenIE export. Canonical provenance required for incremental indexing is always persisted."}
    )
    
    # Preprocessing specific attributes
    text_preprocessor_class_name: str = field(
        default="TextPreprocessor",
        metadata={"help": "Name of the text-based preprocessor to use in preprocessing."}
    )
    preprocess_encoder_name: str = field(
        default="gpt-4o",
        metadata={"help": "Name of the encoder to use in preprocessing (currently implemented specifically for doc chunking)."}
    )
    preprocess_chunk_overlap_token_size: int = field(
        default=128,
        metadata={"help": "Number of overlap tokens between neighbouring chunks."}
    )
    preprocess_chunk_max_token_size: int = field(
        default=None,
        metadata={"help": "Max number of tokens each chunk can contain. If set to None, the whole doc will treated as a single chunk."}
    )
    preprocess_chunk_func: Literal["by_token", "by_word"] = field(default='by_token')
    
    
    # Information extraction specific attributes
    information_extraction_model_name: Literal["openie_openai_gpt", ] = field(
        default="openie_openai_gpt",
        metadata={"help": "Class name indicating which information extraction model to use."}
    )
    openie_mode: Literal["offline", "online", "Transformers-offline"] = field(
        default="online",
        metadata={"help": "Mode of the OpenIE model to use."}
    )
    skip_graph: bool = field(
        default=False,
        metadata={"help": "Whether to skip graph construction or not. Set it to be true when running vllm offline indexing for the first time."}
    )
    
    
    # Embedding specific attributes
    embedding_model_name: str = field(
        default="nvidia/NV-Embed-v2",
        metadata={"help": "Class name indicating which embedding model to use."}
    )
    embedding_batch_size: int = field(
        default=16,
        metadata={"help": "Batch size of calling embedding model."}
    )
    embedding_return_as_normalized: bool = field(
        default=True,
        metadata={"help": "Whether to normalize encoded embeddings not."}
    )
    embedding_max_seq_len: int = field(
        default=2048,
        metadata={"help": "Max sequence length for the embedding model."}
    )
    embedding_model_dtype: Literal["float16", "float32", "bfloat16", "auto"] = field(
        default="auto",
        metadata={"help": "Data type for local embedding model."}
    )
    
    
    
    # Graph construction specific attributes
    synonymy_edge_topk: int = field(
        default=2047,
        metadata={"help": "k for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_query_batch_size: int = field(
        default=1000,
        metadata={"help": "Batch size for query embeddings for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_key_batch_size: int = field(
        default=10000,
        metadata={"help": "Batch size for key embeddings for knn retrieval in buiding synonymy edges."}
    )
    synonymy_edge_sim_threshold: float = field(
        default=0.8,
        metadata={"help": "Similarity threshold to include candidate synonymy nodes."}
    )
    is_directed_graph: bool = field(
        default=False,
        metadata={"help": "Whether the graph is directed or not."}
    )
    
    
    
    # Retrieval specific attributes
    linking_top_k: int = field(
        default=5,
        metadata={"help": "The number of linked nodes at each retrieval step"}
    )
    retrieval_top_k: int = field(
        default=200,
        metadata={"help": "Retrieving k documents at each step"}
    )
    damping: float = field(
        default=0.5,
        metadata={"help": "Damping factor for ppr algorithm."}
    )
    ppr_edge_beta: float = field(
        default=0.0,
        metadata={"help": "Per-query PPR edge weights: fact edges are scaled by (0.05 + best query-fact score on the edge)^beta (the deterministic limit of ant-colony walks without pheromone); 0 keeps the static weights."}
    )
    
    
    # QA specific attributes
    max_qa_steps: int = field(
        default=1,
        metadata={"help": "For answering a single question, the max steps that we use to interleave retrieval and reasoning."}
    )
    qa_top_k: int = field(
        default=5,
        metadata={"help": "Feeding top k documents to the QA model for reading."}
    )
    
    # Save dir (highest level directory)
    save_dir: str = field(
        default=None,
        metadata={"help": "Directory to save all related information. If it's given, will overwrite all default save_dir setups. If it's not given, then if we're not running specific datasets, default to `outputs`, otherwise, default to a dataset-customized output dir."}
    )

    # Vector store backend
    vector_store_type: Literal["parquet", "qdrant", "chroma", "milvus"] = field(
        default="parquet",
        metadata={"help": "Which embedding store backend to use. "
                  "'parquet' (default) stores embeddings in local Parquet files. "
                  "'qdrant' uses a Qdrant vector database (local file or remote). "
                  "'chroma' uses a ChromaDB collection (local file or remote HTTP). "
                  "'milvus' uses Milvus Lite, Milvus server, or Zilliz Cloud."}
    )

    # Qdrant-specific settings (only used when vector_store_type='qdrant')
    qdrant_url: Optional[str] = field(
        default=None,
        metadata={"help": "URL of a remote Qdrant server (e.g. 'http://localhost:6333'). "
                  "If None, a local file-based Qdrant store is used inside save_dir."}
    )
    qdrant_api_key: Optional[str] = field(
        default=None,
        metadata={"help": "API key for Qdrant Cloud or a secured remote Qdrant instance."}
    )

    # ChromaDB-specific settings (only used when vector_store_type='chroma')
    chroma_host: Optional[str] = field(
        default=None,
        metadata={"help": "Hostname of a remote ChromaDB HTTP server. "
                  "If None, a local persistent ChromaDB store is used inside save_dir."}
    )
    chroma_port: int = field(
        default=8000,
        metadata={"help": "Port of the remote ChromaDB HTTP server."}
    )

    # Milvus-specific settings (only used when vector_store_type='milvus')
    milvus_uri: Optional[str] = field(
        default=None,
        metadata={"help": "Milvus URI. If None, MILVUS_URI is used when set; otherwise "
                  "a local Milvus Lite database is created inside save_dir."}
    )
    milvus_token: Optional[str] = field(
        default=None,
        metadata={"help": "Milvus or Zilliz Cloud token. If None, MILVUS_TOKEN is used when set."}
    )
    milvus_db_name: Optional[str] = field(
        default=None,
        metadata={"help": "Milvus database name. If None, MILVUS_DB_NAME is used when set."}
    )
    milvus_consistency_level: Optional[Literal["Strong", "Session", "Bounded", "Eventually"]] = field(
        default=None,
        metadata={"help": "Milvus consistency level. If None, MILVUS_CONSISTENCY_LEVEL is used "
                  "when set; otherwise the Milvus client default is used."}
    )
    
    
    
    # Dataset running specific attributes
    ## Dataset running specific attributes -> General
    dataset: Optional[Literal['hotpotqa', 'hotpotqa_train', 'musique', '2wikimultihopqa']] = field(
        default=None,
        metadata={"help": "Dataset to use. If specified, it means we will run specific datasets. If not specified, it means we're running freely."}
    )
    ## Dataset running specific attributes -> Graph
    graph_type: Literal[
        'dpr_only', 
        'entity', 
        'passage_entity', 'relation_aware_passage_entity',
        'passage_entity_relation', 
        'facts_and_sim_passage_node_unidirectional',
    ] = field(
        default="facts_and_sim_passage_node_unidirectional",
        metadata={"help": "Type of graph to use in the experiment."}
    )
    corpus_len: Optional[int] = field(
        default=None,
        metadata={"help": "Length of the corpus to use."}
    )

    # Additive settings are kept after the original fields to preserve positional compatibility.
    llm_supports_max_completion_tokens: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether a chat-completions endpoint accepts max_completion_tokens. When unset, official OpenAI and Azure endpoints and registered gateways that document it use max_completion_tokens; other endpoints use max_tokens."}
    )
    azure_api_version: Optional[str] = field(
        default=None,
        metadata={"help": "Azure OpenAI API version for chat completions."}
    )
    azure_chat_deployment: Optional[str] = field(
        default=None,
        metadata={"help": "Azure OpenAI deployment name for chat completions; defaults to llm_name."}
    )
    azure_embedding_api_version: Optional[str] = field(
        default=None,
        metadata={"help": "Azure OpenAI API version for embeddings; defaults to azure_api_version."}
    )
    azure_embedding_deployment: Optional[str] = field(
        default=None,
        metadata={"help": "Azure OpenAI deployment name for embeddings; defaults to embedding_model_name."}
    )
    openie_max_workers: int = field(
        default=8,
        metadata={"help": "Maximum number of concurrent online OpenIE requests."}
    )
    openie_ner_max_tokens: int = field(
        default=2048,
        metadata={"help": "Maximum output tokens for each online OpenIE NER request. Sized to leave room for reasoning tokens."}
    )
    openie_triple_max_tokens: int = field(
        default=4096,
        metadata={"help": "Maximum output tokens for each online OpenIE triple request. Sized to leave room for reasoning tokens."}
    )
    embedding_request_timeout: float = field(
        default=60.0,
        metadata={"help": "Timeout in seconds for HTTP embedding requests."}
    )
    embedding_provider: Optional[Literal["openai", "transformers", "vllm", "gritlm", "nvembed", "contriever", "cohere"]] = field(
        default=None,
        metadata={"help": "Explicit embedding provider. When unset, the legacy model-name routing rules are used."}
    )
    vector_store_namespace: Optional[str] = field(
        default=None,
        metadata={"help": "Stable, unique index namespace for vector database collections. Defaults to a fingerprint of the working directory."}
    )
    llm_api_key_env: Optional[str] = field(
        default=None,
        metadata={"help": "Name of the environment variable holding the LLM API key. When unset, OpenAI-compatible endpoints use OPENAI_API_KEY and named gateways use their registered variable."}
    )
    embedding_api_key_env: Optional[str] = field(
        default=None,
        metadata={"help": "Name of the environment variable holding the OpenAI-compatible embedding API key. When unset, OPENAI_API_KEY is used."}
    )
    
    
    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        if self.openie_mode not in {"online", "offline", "Transformers-offline"}:
            raise ValueError(f"Unsupported openie_mode: {self.openie_mode}")
        if self.embedding_provider not in {None, "openai", "transformers", "vllm", "gritlm", "nvembed", "contriever", "cohere"}:
            raise ValueError(f"Unsupported embedding_provider: {self.embedding_provider}")
        if self.vector_store_namespace is not None and (not isinstance(self.vector_store_namespace, str) or not self.vector_store_namespace.strip()):
            raise ValueError("vector_store_namespace must be a non-empty string when set.")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1 when set.")
        if self.max_retry_attempts < 0:
            raise ValueError("max_retry_attempts cannot be negative.")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2 when set.")
        if (self.azure_api_version or self.azure_chat_deployment) and not self.azure_endpoint:
            raise ValueError("azure_endpoint is required when Azure chat settings are configured.")
        if (self.azure_embedding_api_version or self.azure_embedding_deployment) and not self.azure_embedding_endpoint:
            raise ValueError("azure_embedding_endpoint is required when Azure embedding settings are configured.")
        if self.openie_max_workers < 1:
            raise ValueError("openie_max_workers must be at least 1.")
        if self.openie_ner_max_tokens < 1 or self.openie_triple_max_tokens < 1:
            raise ValueError("OpenIE token limits must be at least 1.")
        if self.num_gen_choices != 1:
            raise ValueError("num_gen_choices must be 1 because HippoRAG consumes one response per inference call.")
        if self.embedding_batch_size < 1:
            raise ValueError("embedding_batch_size must be at least 1.")
        if self.embedding_request_timeout <= 0:
            raise ValueError("embedding_request_timeout must be greater than 0.")
        if self.linking_top_k < 0:
            raise ValueError("linking_top_k cannot be negative; use 0 to disable graph fact linking.")
        if self.synonymy_edge_topk < 1 or self.synonymy_edge_query_batch_size < 1 or self.synonymy_edge_key_batch_size < 1:
            raise ValueError("Synonym KNN top-k and batch sizes must be at least 1.")
        if not -1 <= self.synonymy_edge_sim_threshold <= 1:
            raise ValueError("synonymy_edge_sim_threshold must be between -1 and 1.")
        if self.retrieval_top_k < 1 or self.qa_top_k < 1:
            raise ValueError("retrieval_top_k and qa_top_k must be at least 1.")
        if self.max_qa_steps < 1:
            raise ValueError("max_qa_steps must be at least 1.")
        if self.passage_node_weight < 0:
            raise ValueError("passage_node_weight cannot be negative.")
        if self.rerank_pool < 1 or self.rerank_weight < 0:
            raise ValueError("rerank_pool must be at least 1 and rerank_weight non-negative.")
        if self.rerank_link_weight < 0 or self.rerank_link_facts < 1:
            raise ValueError("rerank_link_weight must be non-negative and rerank_link_facts at least 1.")
        if self.ppr_edge_beta < 0:
            raise ValueError("ppr_edge_beta cannot be negative.")
        if self.fact_filter not in ("llm", "none", "ce"):
            raise ValueError("fact_filter must be llm, none or ce.")
        if self.fact_filter == "ce" and not self.rerank_model_name:
            raise ValueError("fact_filter=ce needs rerank_model_name.")
        if self.empty_filter_facts < 0:
            raise ValueError("empty_filter_facts cannot be negative.")
        if self.rerank_chain_beam < 0 or self.rerank_chain_depth < 1 or self.rerank_chain_n < 1:
            raise ValueError("rerank_chain_beam must be non-negative, rerank_chain_depth and rerank_chain_n at least 1.")
        if self.rerank_link_scale not in ("", "fill", "max"):
            raise ValueError("rerank_link_scale must be empty, fill or max.")
        if self.rerank_link_control not in ("", "random", "query", "boost"):
            raise ValueError("rerank_link_control must be empty, random, query or boost.")
        if self.rerank_bridge_top < 0 or self.rerank_bridge_weight < 0:
            raise ValueError("rerank_bridge_top and rerank_bridge_weight must be non-negative.")
        if self.bm25_top_k < 0:
            raise ValueError("bm25_top_k must be non-negative.")
        if self.select_top < 0 or self.select_llm not in ("qa", "index"):
            raise ValueError("select_top must be non-negative and select_llm qa or index.")
        if self.bge_top_k < 0 or self.bge_fuse_weight < 0 or self.bge_mode not in ("pool", "fuse"):
            raise ValueError("bge_top_k and bge_fuse_weight must be non-negative and bge_mode pool or fuse.")
        if self.reseed_top_passages < 0 or self.reseed_weight < 0:
            raise ValueError("reseed_top_passages and reseed_weight must be non-negative.")
        if self.coverage_seed_bonus < 0 or self.coverage_link_bonus < 0 or self.coverage_pool < 1:
            raise ValueError("coverage bonuses must be non-negative and coverage_pool at least 1.")
        if self.seed_balance_alpha is not None and not 0 <= self.seed_balance_alpha <= 1:
            raise ValueError("seed_balance_alpha must be between 0 and 1.")
        if not 0 < self.damping < 1:
            raise ValueError("damping must be strictly between 0 and 1.")
        if self.save_dir is None: # If save_dir not given
            if self.dataset is None: self.save_dir = 'outputs' # running freely
            else: self.save_dir = os.path.join('outputs', self.dataset) # customize your dataset's output dir here
        logger.debug(f"Initializing the highest level of save_dir to be {self.save_dir}")
