"""Application settings.

Every value can be overridden with an environment variable prefixed ``PKS_`` (e.g. ``PKS_LLM_MODEL=llama3.1``)
or via a ``.env`` file in the project root.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PKS_", env_file=BASE_DIR / ".env", extra="ignore")

    # Server — bound to loopback only: this is a single-laptop system
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    # Host headers the server answers to; blocks DNS-rebinding attacks from websites open in your browser
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]

    # Storage
    storage_dir: Path = BASE_DIR / "storage"
    max_upload_mb: int = Field(default=200, gt=0)

    # Local LLM (Ollama)
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b"
    llm_num_ctx: int = Field(default=8192, ge=2048)
    llm_max_answer_tokens: int = Field(default=1024, gt=0)
    llm_timeout_s: float = Field(default=300, gt=0)

    # Embeddings & reranking (sentence-transformers). CPU by default to leave GPU memory for the LLM.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Checks each cited answer sentence is actually entailed by the passage it cites. Empty string disables it.
    verifier_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    ml_device: str = "cpu"

    # Chunking
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0)

    # Retrieval
    dense_candidates: int = Field(default=30, gt=0)
    sparse_candidates: int = Field(default=30, gt=0)
    rerank_candidates: int = Field(default=20, gt=0)
    top_k: int = Field(default=6, gt=0)
    # Minimum cross-encoder relevance (0-1) for a passage to be shown to the LLM.
    # Below this nothing is "evidence" and the question is answered with "not found" without calling the LLM.
    min_relevance: float = Field(default=0.1, ge=0, le=1)
    max_context_chars: int = Field(default=12000, gt=0)
    history_turns: int = Field(default=3, ge=0)

    # Summaries: generated in the background for every document after indexing
    auto_summarize: bool = True
    summary_excerpts: int = Field(default=10, gt=0)

    # Optional web search (only used when explicitly toggled per question)
    web_search_results: int = Field(default=4, ge=1, le=10)

    @property
    def files_dir(self) -> Path:
        return self.storage_dir / "files"

    @property
    def tmp_dir(self) -> Path:
        return self.storage_dir / "tmp"

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "library.sqlite3"

    @property
    def vector_dir(self) -> Path:
        return self.storage_dir / "vectors"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        for d in (self.storage_dir, self.files_dir, self.tmp_dir, self.vector_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
