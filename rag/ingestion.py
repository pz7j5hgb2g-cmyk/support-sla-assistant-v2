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


def load_and_chunk_bytes(
    file_name: str,
    file_bytes: bytes,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[DocumentChunk]:
    """Extract text from uploaded/bundled bytes and return DocumentChunk items."""
    raw_text = extract_text_from_bytes(file_name, file_bytes)
    cleaned = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())
    if not cleaned:
        return []

    chunks: List[DocumentChunk] = []
    start = 0
    chunk_id = 0
    step = max(1, chunk_size - overlap)

    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    source=file_name,
                    chunk_id=chunk_id,
                    text=piece,
                )
            )
            chunk_id += 1
        start += step

    return chunks


def load_and_chunk_file(
    filepath: Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[DocumentChunk]:
    """Load a local file path and return DocumentChunk items."""
    path = Path(filepath)
    return load_and_chunk_bytes(
        path.name,
        path.read_bytes(),
        chunk_size=chunk_size,
        overlap=overlap,
    )
