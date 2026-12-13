from typing import Any, Dict, List
import numpy as np

from rag.embeddings import cosine_similarity_matrix, embed_texts
from rag.generator import generate_grounded_answer
from rag.ingestion import DocumentChunk, chunk_text, extract_text_from_bytes


class RAGPipeline:
    """In-memory RAG pipeline supporting multi-document ingestion, removal, and citation."""

    def __init__(
        self,
        chat_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        top_k: int = 4,
        request_timeout: float = 30.0,
    ) -> None:
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.request_timeout = request_timeout
        self._chunks: List[DocumentChunk] = []
        self._embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _rebuild_embeddings_for_remaining(self, api_key: str) -> None:
        """Rebuild the embedding matrix cleanly from current chunks."""
        if not self._chunks:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            return
        self._embeddings = embed_texts(
            texts=[c.text for c in self._chunks],
            api_key=api_key,
            model=self.embed_model,
            timeout=self.request_timeout,
        )

    def ingest_file(self, file_name: str, file_bytes: bytes, api_key: str) -> int:
        """Extract, chunk, embed, and store a document (replaces existing doc of same name)."""
        raw_text = extract_text_from_bytes(file_name=file_name, file_bytes=file_bytes)
        new_chunks = chunk_text(
            text=raw_text,
            source=file_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not new_chunks:
            raise ValueError(f"No usable text chunks could be created from '{file_name}'.")

        new_vectors = embed_texts(
            texts=[c.text for c in new_chunks],
            api_key=api_key,
            model=self.embed_model,
            timeout=self.request_timeout,
        )

        # Remove any prior chunks with the same source name before appending.
        existing_indices = [i for i, c in enumerate(self._chunks) if c.source != file_name]
        if existing_indices:
            self._chunks = [self._chunks[i] for i in existing_indices]
            if self._embeddings.size > 0 and len(existing_indices) == self._embeddings.shape[0]:
                self._embeddings = self._embeddings[existing_indices]
            else:
                self._rebuild_embeddings_for_remaining(api_key=api_key)
        else:
            self._chunks = []
            self._embeddings = np.empty((0, 0), dtype=np.float32)

        self._chunks.extend(new_chunks)
        if self._embeddings.size == 0:
            self._embeddings = new_vectors
        else:
            self._embeddings = np.vstack([self._embeddings, new_vectors])

        return len(new_chunks)

    def remove_document(self, source_name: str) -> None:
        """Remove all chunks belonging to a given source document."""
        keep_indices = [i for i, c in enumerate(self._chunks) if c.source != source_name]
        self._chunks = [self._chunks[i] for i in keep_indices]
        if not keep_indices:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
        elif self._embeddings.size > 0 and self._embeddings.shape[0] > max(keep_indices):
            self._embeddings = self._embeddings[keep_indices]
        else:
            self._embeddings = np.empty((0, 0), dtype=np.float32)

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return a summary list of indexed source documents and their chunk counts."""
        counts: Dict[str, int] = {}
        for chunk in self._chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return [{"source": src, "chunks": cnt} for src, cnt in counts.items()]

    def retrieve(self, question: str, api_key: str) -> List[Dict[str, Any]]:
        """Embed the question and return top-k chunks ranked by cosine similarity."""
        if not self._chunks or self._embeddings.size == 0:
            return []

        q_matrix = embed_texts(
            texts=[question],
            api_key=api_key,
            model=self.embed_model,
            timeout=self.request_timeout,
        )
        if q_matrix.size == 0:
            return []

        scores = cosine_similarity_matrix(q_matrix[0], self._embeddings)
        if scores.size == 0:
            return []

        top_indices = np.argsort(scores)[::-1][: self.top_k]
        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            i = int(idx)
            chunk = self._chunks[i]
            results.append(
                {
                    "index": rank,
                    "source": chunk.source,
                    "chunk_id": chunk.chunk_id,
                    "score": float(scores[i]),
                    "text": chunk.text,
                }
            )
        return results

    def answer_question(self, question: str, api_key: str) -> Dict[str, Any]:
        """Retrieve relevant chunks and generate a cited answer."""
        retrieved = self.retrieve(question=question, api_key=api_key)
        if not retrieved:
            return {
                "answer": "No indexed context chunks are available to answer this question.",
                "citations": [],
                "chunks": [],
            }

        answer = generate_grounded_answer(
            question=question,
            retrieved_chunks=retrieved,
            api_key=api_key,
            model=self.chat_model,
            timeout=self.request_timeout,
        )

        citations = [
            {
                "index": item["index"],
                "source": item["source"],
                "chunk_id": item["chunk_id"],
                "score": item["score"],
            }
            for item in retrieved
        ]

        return {
            "answer": answer,
            "citations": citations,
            "chunks": retrieved,
        }
