from sentence_transformers import SentenceTransformer
import numpy as np
from config import HF_MODEL

_model = SentenceTransformer(HF_MODEL)


def embed_text(text: str) -> list[float]:
    """Embed a single string, returning a plain Python list."""
    vec = _model.encode(text, normalize_embeddings=True)
    return vec.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings efficiently."""
    vecs = _model.encode(texts, normalize_embeddings=True, batch_size=32)
    return vecs.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    av, bv = np.array(a), np.array(b)
    denom = (np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denom) if denom > 0 else 0.0