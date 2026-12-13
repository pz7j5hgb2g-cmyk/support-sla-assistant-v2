from typing import Any, Dict, List
import numpy as np

from rag.embeddings import cosine_similarity_matrix


class VectorStore:
    """In-memory vector store for indexed document chunks and cosine similarity search."""

    def __init__(self) -> None:
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def add_documents(self, chunks: List[Any], vectors: np.ndarray) -> None:
        """Store normalized chunk dicts/dataclasses alongside their embedding vectors."""
        if not chunks or vectors.size == 0:
            return

        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)

        normalized_chunks: List[Dict[str, Any]] = []
        for idx, item in enumerate(chunks):
            if isinstance(item, dict):
                normalized_chunks.append(
                    {
                        "text": item.get("text", ""),
                        "source": item.get("source", "unknown"),
                        "chunk_id": item.get("chunk_id", idx),
                    }
                )
            else:
                normalized_chunks.append(
                    {
                        "text": getattr(item, "text", ""),
                        "source": getattr(item, "source", "unknown"),
                        "chunk_id": getattr(item, "chunk_id", idx),
                    }
                )

        if self.embeddings.size == 0:
            self.embeddings = vecs
        else:
            self.embeddings = np.vstack([self.embeddings, vecs])

        self.chunks.extend(normalized_chunks)

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> List[Dict[str, Any]]:
        """Return top_k most similar chunks with similarity scores."""
        if not self.chunks or self.embeddings.size == 0:
            return []

        scores = cosine_similarity_matrix(query_vec, self.embeddings)
        if scores.size == 0:
            return []

        k = min(max(1, top_k), len(self.chunks))
        top_indices = np.argsort(-scores)[:k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            i = int(idx)
            chunk = dict(self.chunks[i])
            chunk["score"] = float(scores[i])
            results.append(chunk)

        return results
