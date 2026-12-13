from typing import List
import numpy as np
from openai import OpenAI


def embed_texts(
    texts: List[str],
    api_key: str,
    model: str = "text-embedding-3-small",
    timeout: float = 30.0,
) -> np.ndarray:
    """Generate a 2D float32 array of embeddings for a list of non-empty strings."""
    if not api_key:
        raise ValueError("OpenAI API key is required to generate embeddings.")
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return np.empty((0, 0), dtype=np.float32)

    client = OpenAI(api_key=api_key, timeout=timeout)
    vectors: List[List[float]] = []
    batch_size = 100

    for i in range(0, len(cleaned), batch_size):
        batch = cleaned[i : i + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        batch_vectors = [item.embedding for item in response.data]
        vectors.extend(batch_vectors)

    return np.asarray(vectors, dtype=np.float32)


def cosine_similarity_matrix(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity scores between a 1D query vector and a 2D document matrix."""
    if doc_matrix.size == 0 or query_vec.size == 0:
        return np.empty((0,), dtype=np.float32)

    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    m = np.asarray(doc_matrix, dtype=np.float32)

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return np.zeros((m.shape[0],), dtype=np.float32)

    m_norms = np.linalg.norm(m, axis=1)
    denom = m_norms * q_norm
    scores = np.zeros((m.shape[0],), dtype=np.float32)
    valid = denom > 0.0
    scores[valid] = (m[valid] @ q) / denom[valid]
    return scores
