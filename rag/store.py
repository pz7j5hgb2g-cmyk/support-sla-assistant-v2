from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PolicyChunk:
    """A single chunk of text from a support or SLA document."""

    source: str
    chunk_id: int
    content: str


class PolicyStore:
    """Stores policy chunks and retrieves matching sections using TF-IDF cosine similarity."""

    def __init__(self, chunk_size: int = 600, overlap: int = 100) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: List[PolicyChunk] = []
        self.documents: List[str] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None

    @staticmethod
    def read_bytes(filename: str, data: bytes) -> str:
        """Extract text from .txt, .md, or .pdf bytes."""
        if not data:
            raise ValueError(f"'{filename}' is empty.")

        suffix = Path(filename).suffix.lower()
        if suffix in {".txt", ".md"}:
            return data.decode("utf-8", errors="replace")

        if suffix == ".pdf":
            reader = PdfReader(BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p)
            if not text:
                raise ValueError(f"No readable text found in '{filename}'.")
            return text

        raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md, or .pdf.")

    def _make_chunks(self, text: str, source: str) -> List[PolicyChunk]:
        """Split text into overlapping chunks."""
        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not cleaned:
            return []

        chunks: List[PolicyChunk] = []
        step = max(1, self.chunk_size - self.overlap)
        start = 0
        chunk_num = 0

        while start < len(cleaned):
            piece = cleaned[start : start + self.chunk_size].strip()
            if piece:
                chunks.append(PolicyChunk(source=source, chunk_id=chunk_num, content=piece))
                chunk_num += 1
            if start + self.chunk_size >= len(cleaned):
                break
            start += step

        return chunks

    def add_document(self, filename: str, data: bytes) -> int:
        """Ingest a document if not already loaded. Returns number of chunks added."""
        if filename in self.documents:
            return 0

        raw_text = self.read_bytes(filename, data)
        new_chunks = self._make_chunks(raw_text, source=filename)
        if not new_chunks:
            return 0

        self.chunks.extend(new_chunks)
        self.documents.append(filename)
        self.matrix = self.vectorizer.fit_transform([c.content for c in self.chunks])
        return len(new_chunks)

    def add_text(self, filename: str, text: str) -> int:
        """Ingest plain text directly."""
        return self.add_document(filename, text.encode("utf-8"))

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        """Return top_k most relevant chunks with similarity scores."""
        if not self.chunks or self.matrix is None or not query.strip():
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        k = min(max(1, top_k), len(self.chunks))
        top_indices = np.argsort(-scores)[:k]

        return [
            {
                "source": self.chunks[int(i)].source,
                "chunk_id": self.chunks[int(i)].chunk_id,
                "content": self.chunks[int(i)].content,
                "score": float(scores[int(i)]),
            }
            for i in top_indices
        ]
