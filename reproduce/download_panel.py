"""Fetch the weights of the CE panel (zero-shot reranker panel): config, tokenizer, and code files, safetensors when the repo has them."""
from huggingface_hub import HfApi, snapshot_download

for repo in ("cross-encoder/ms-marco-MiniLM-L-12-v2", "castorini/monot5-base-msmarco", "jinaai/jina-reranker-v2-base-multilingual", "BAAI/bge-reranker-large"):
    files = [f.rfilename for f in HfApi().model_info(repo, files_metadata=False).siblings]
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "pytorch_model*.bin"
    print(repo, "weights:", weights, flush=True)
    print(snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model", "*.py", weights]), flush=True)
print("done", flush=True)
