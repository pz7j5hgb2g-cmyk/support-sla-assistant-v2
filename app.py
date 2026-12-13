import io
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from google import genai
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(
    page_title="Customer Support & SLA Knowledge Assistant",
    page_icon="📘",
    layout="wide",
)

# Load GEMINI_API_KEY from Streamlit secrets if present
if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    return data.decode("utf-8", errors="replace").strip()


def chunk_text(text: str, source: str, chunk_size: int = 700, overlap: int = 120) -> List[Dict]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []

    chunks: List[Dict] = []
    start = 0
    chunk_id = 0
    step = max(1, chunk_size - overlap)

    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append({"source": source, "chunk_id": chunk_id, "text": piece})
            chunk_id += 1
        start += step

    return chunks


class LocalRetriever:
    """Free local TF-IDF retriever so indexing costs $0 and never hits embedding quotas."""

    def __init__(self) -> None:
        self.chunks: List[Dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None

    def add_chunks(self, new_chunks: List[Dict]) -> None:
        if not new_chunks:
            return
        self.chunks.extend(new_chunks)
        corpus = [c["text"] for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(-scores)[: min(top_k, len(self.chunks))]
        results = []
        for idx in top_idx:
            i = int(idx)
            item = dict(self.chunks[i])
            item["score"] = float(scores[i])
            results.append(item)
        return results


def answer_question(question: str, chunks: List[Dict]) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in Streamlit Secrets.")

    if not chunks:
        return "No relevant policy sections were found."

    context = "\n\n---\n\n".join(
        f"[{c['source']}, Chunk {c['chunk_id']}]\n{c['text']}" for c in chunks
    )

    prompt = f"""You are a Customer Support & SLA Knowledge Assistant.
Answer ONLY using the policy excerpts below. Cite the source name and chunk ID inline (e.g., [policy.md, Chunk 0]).
If the answer is not in the excerpts, say you cannot find it in the uploaded documents.

Policy Excerpts:
{context}

Question: {question}"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text or ""


if "retriever" not in st.session_state:
    st.session_state.retriever = LocalRetriever()
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Customer Support & SLA Knowledge Assistant")
st.caption("Free school project RAG assistant powered by Google Gemini + local search.")

with st.sidebar:
    st.header("Knowledge Base")
    if not os.environ.get("GEMINI_API_KEY"):
        st.warning("Add `GEMINI_API_KEY` to Streamlit Secrets.")

    sample_path = Path("data/sample_policies/returns_and_sla.md")
    if sample_path.exists() and st.button("Load Sample Policy Doc", use_container_width=True):
        if sample_path.name not in st.session_state.indexed_files:
            chunks = chunk_text(
                extract_text(sample_path.name, sample_path.read_bytes()),
                sample_path.name,
            )
            st.session_state.retriever.add_chunks(chunks)
            st.session_state.indexed_files.append(sample_path.name)
            st.success(f"Loaded {sample_path.name} ({len(chunks)} chunks)")

    uploads = st.file_uploader(
        "Upload docs (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploads:
        for f in uploads:
            if f.name not in st.session_state.indexed_files:
                chunks = chunk_text(extract_text(f.name, f.read()), f.name)
                st.session_state.retriever.add_chunks(chunks)
                st.session_state.indexed_files.append(f.name)
                st.success(f"Loaded {f.name} ({len(chunks)} chunks)")

    st.divider()
    st.subheader("Active Files")
    for name in st.session_state.indexed_files:
        st.markdown(f"- `{name}`")

    if st.button("Reset Chat & Docs", use_container_width=True):
        st.session_state.retriever = LocalRetriever()
        st.session_state.indexed_files = []
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question about SLA response times, returns, or escalations...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if not st.session_state.indexed_files:
            msg = "Load or upload a policy document in the sidebar first."
            st.info(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
        else:
            with st.spinner("Searching and generating answer..."):
                try:
                    top_chunks = st.session_state.retriever.search(query, top_k=4)
                    reply = answer_question(query, top_chunks)
                    st.markdown(reply)
                    with st.expander("Retrieved Excerpts"):
                        for c in top_chunks:
                            st.markdown(f"**{c['source']}** · Chunk {c['chunk_id']} · Score `{c['score']:.2f}`")
                            st.text(c["text"])
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                except Exception as exc:
                    err = f"Error: {exc}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})
