"""Local embedding and reranking models (sentence-transformers)."""

import logging
import math
import os
import threading
from collections.abc import Sequence

# Model-loading progress bars are noise in server logs
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

log = logging.getLogger(__name__)


def _load(cls, name: str, device: str, **kwargs):
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    # Prefer the local cache so startup works fully offline; only hit the network on first run
    try:
        return cls(name, device=device, local_files_only=True, **kwargs)
    except Exception:
        log.info("Model %s not cached locally, downloading once...", name)
        return cls(name, device=device, **kwargs)


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu", query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        self._model = _load(SentenceTransformer, model_name, device)
        self._query_prefix = query_prefix
        self._lock = threading.Lock()  # torch modules aren't guaranteed thread-safe
        self.dimension = self._model.get_embedding_dimension()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            vecs = self._model.encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            vec = self._model.encode(self._query_prefix + text, normalize_embeddings=True, show_progress_bar=False)
        return vec.tolist()


class Reranker:
    """Cross-encoder relevance scorer. Returns probabilities in [0, 1] so thresholds are interpretable."""

    def __init__(self, model_name: str, device: str = "cpu"):
        import torch
        from sentence_transformers import CrossEncoder

        self._model = _load(CrossEncoder, model_name, device, max_length=512)
        self._identity = torch.nn.Identity()
        self._lock = threading.Lock()

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            logits = self._model.predict(
                [(query, t) for t in texts], activation_fn=self._identity, show_progress_bar=False
            )
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]


class ClaimVerifier:
    """Natural-language-inference model: does a premise (source text) entail a hypothesis (an answer sentence)?"""

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self._model = _load(CrossEncoder, model_name, device, max_length=512)
        labels = {v.lower(): k for k, v in self._model.config.id2label.items()}
        self._entailment = labels["entailment"]
        self._lock = threading.Lock()

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Probability that each (premise, hypothesis) pair is an entailment."""
        if not pairs:
            return []
        with self._lock:
            probs = self._model.predict(list(pairs), apply_softmax=True, show_progress_bar=False)
        return [float(p[self._entailment]) for p in probs]
