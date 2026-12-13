from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List
from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk derived from an ingested source document."""

    source: str
    chunk_id: int
    text: str


def extract_text_from_bytes(file_name: str, file_bytes: bytes) -> str:
    """Extract UTF-8 or PDF text content from uploaded or bundled document bytes."""
    if not file_bytes:
        raise ValueError(f"File '{file_name}' is empty.")

    ext = Path(file_name).suffix.lower()
    if ext in {".txt", ".md"}:
        return file_bytes.decode("utf-8", errors="replace").strip()

    if ext == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))
        pages: List[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
        combined = "\n\n".join(pages).strip()
        if not combined:
            raise ValueError(f"No extractable text found in PDF '{file_name}'.")
        return combined

    raise ValueError(f"Unsupported file type '{ext}' for '{file_name}'. Use .txt, .md, or .pdf.")


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """Split normalized text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()
    if not normalized:
        return []

    chunks: List[DocumentChunk] = []
    start = 0
    chunk_id = 0
    step = chunk_size - chunk_overlap
    length = len(normalized)

    while start < length:
        end = min(start + chunk_size, length)
        segment = normalized[start:end].strip()
        if segment:
            chunks.append(DocumentChunk(source=source, chunk_id=chunk_id, text=segment))
            chunk_id += 1
        if end >= length:
            break
        start += step

    return chunks
