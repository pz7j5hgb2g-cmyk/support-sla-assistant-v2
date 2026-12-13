import os
from typing import List
import numpy as np
from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-004"


def _get_client() -> OpenAI:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def embed_texts(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Embed a list of text chunks into a 2D float32 numpy array."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    client = _get_client()
    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in response.data])

    return np.array(all_embeddings, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single user query into a 1D float32 numpy array."""
    vectors = embed_texts([query], batch_size=1)
    return vectors[0]


def cosine_similarity_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and 2D document vectors."""
    if doc_vecs.size == 0 or query_vec.size == 0:
        return np.empty((0,), dtype=np.float32)

    q = query_vec.astype(np.float32).reshape(1, -1)
    d = doc_vecs.astype(np.float32)

    q_norm = np.linalg.norm(q, axis=1, keepdims=True) + 1e-10
    d_norm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-10

    sims = np.dot(d / d_norm, (q / q_norm).T).squeeze(-1)
    return sims
