import os
import pickle
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from config_loader import load_config

cfg = load_config()

try:
    import faiss  # type: ignore
    from sentence_transformers import SentenceTransformer  # type: ignore

    FAISS_AVAILABLE = True
except Exception:
    faiss = None  # type: ignore
    SentenceTransformer = None  # type: ignore
    FAISS_AVAILABLE = False

_MODEL_CACHE: Optional[SentenceTransformer] = None


def _get_model() -> Optional[SentenceTransformer]:
    global _MODEL_CACHE
    if not FAISS_AVAILABLE:
        return None
    if _MODEL_CACHE is None:
        _MODEL_CACHE = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL_CACHE


def _embed_texts(texts: List[str]) -> np.ndarray:
    model = _get_model()
    if model is None:
        rng = np.random.RandomState(42)
        return rng.randn(len(texts), 384).astype("float32")
    embs = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embs.astype("float32")


def build_faiss_index(texts: List[str], meta_rows: List[Dict[str, Any]]) -> None:
    """
    Build a single FAISS index for all training rows.
    """
    if not FAISS_AVAILABLE:
        print("[RAG] FAISS or sentence-transformers not available. Skipping index build.")
        return

    if not texts:
        print("[RAG] No texts provided, skipping FAISS index build.")
        return

    faiss_dir = cfg["paths"]["faiss_dir"]
    index_path = cfg["paths"]["index_path"]
    meta_path = cfg["paths"]["meta_path"]
    os.makedirs(faiss_dir, exist_ok=True)

    print("[RAG] Embedding training rows for FAISS index...")
    embs = _embed_texts(texts)
    dim = embs.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    faiss.write_index(index, index_path)

    with open(meta_path, "wb") as f:
        pickle.dump(meta_rows, f)

    print("[RAG] FAISS index built with {} rows.".format(len(texts)))


def _load_index_and_meta() -> Tuple[Optional[Any], Optional[List[Dict[str, Any]]]]:
    if not FAISS_AVAILABLE:
        return None, None
    index_path = cfg["paths"]["index_path"]
    meta_path = cfg["paths"]["meta_path"]
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta


def query_index(query: str, k: int = 10) -> List[Dict[str, Any]]:
    """
    Query the FAISS index with a text query.
    Returns list of metadata rows (dicts).
    """
    if not FAISS_AVAILABLE:
        return []

    index, meta = _load_index_and_meta()
    if index is None or meta is None or len(meta) == 0:
        return []

    emb = _embed_texts([query])
    D, I = index.search(emb, min(k, len(meta)))
    results: List[Dict[str, Any]] = []
    for idx in I[0]:
        if 0 <= idx < len(meta):
            results.append(meta[idx])
    return results
