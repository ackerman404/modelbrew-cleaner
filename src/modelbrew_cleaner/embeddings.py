"""
Shared embedding wrapper used by semantic_dedup, clustering, concepts, diversity.

Lazy-loads sentence-transformers so the importing app doesn't pay the cost at import.
Model is cached at module level after first use.
"""
from __future__ import annotations

import os
import numpy as np
from typing import List

from modelbrew_cleaner.text_utils import extract_text

_MODEL = None
_MODEL_NAME = os.environ.get("CLEANER_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def is_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def embed_rows(rows, batch_size: int = 64) -> np.ndarray:
    """Embed canonical rows. Returns (N, D) float32 array, L2-normalized."""
    texts = [extract_text(r) or "" for r in rows]
    return embed_texts(texts, batch_size=batch_size)


def embed_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.astype(np.float32)
