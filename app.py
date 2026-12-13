import os
from pathlib import Path
import streamlit as st

from rag.ingestion import load_and_chunk_bytes, load_and_chunk_file
from rag.embeddings import embed_texts, embed_query
from rag.retrieval import VectorStore
from rag.generation import generate_answer

st.set_page_config(
    page_title="Customer Support & SLA Knowledge Assistant",
    page_icon="📘",
    layout="wide",
)

if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Customer Support & SLA Knowledge Assistant")
st.caption("Ask policy, SLA, refund, and escalation questions grounded in your uploaded support documentation.")

with st.sidebar:
    st.header("Knowledge Base")

    if not os.environ.get("GEMINI_API_KEY"):
        st.warning("Missing GEMINI_API_KEY. Add it to Streamlit Secrets.")

    sample_path = Path("data/sample_policies/returns_and_sla.md")
    if sample_path.exists():
        if st.button("Load Sample Policy Doc", use_container_width=True):
            if sample_path.name not in st.session_state.indexed_files:
                with st.spinner("Indexing sample policy..."):
                    try:
                        chunks = load_and_chunk_file(sample_path)
                        vectors = embed_texts([c["text"] for c in chunks])
                        st.session_state.vector_store.add_documents(chunks, vectors)
                        st.session_state.indexed_files.append(sample_path.name)
                        st.success(f"Indexed {sample_path.name} ({len(chunks)} chunks)")
                    except Exception as e:
                        st.error(f"Failed to index sample doc: {e}")
            else:
                st.info("Sample policy is already loaded.")

    uploaded_files = st.file_uploader(
        "Upload support docs (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.indexed_files:
                with st.spinner(f"Indexing {file.name}..."):
                    try:
                        chunks = load_and_chunk_bytes(file.name, file.read())
                        if not chunks:
                            st.warning(f"No readable text found in {file.name}.")
                            continue
                        vectors = embed_texts([c["text"] for c in chunks])
                        st.session_state.vector_store.add_documents(chunks, vectors)
                        st.session_state.indexed_files.append(file.name)
                        st.success(f"Indexed {file.name} ({len(chunks)} chunks)")
                    except Exception as e:
                        st.error(f"Error indexing {file.name}: {e}")

    st.divider()
    st.subheader("Active Documents")
    if st.session_state.indexed_files:
        for fname in st.session_state.indexed_files:
            st.markdown(f"- `{fname}`")
    else:
        st.caption("No documents indexed yet.")

    if st.button("Clear Knowledge Base", use_container_width=True):
        st.session_state.vector_store = VectorStore()
        st.session_state.indexed_files = []
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Retrieved Policy Excerpts"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** (Chunk {src['chunk_id']} · Score: `{src['score']:.2f}`)"
                    )
                    st.text(src["text"])

prompt = st.chat_input("Ask a question about returns, refunds, or SLA tiers...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not st.session_state.indexed_files:
            reply = "No policy documents are currently indexed. Please load the sample policy document or upload `.txt`, `.md`, or `.pdf` files in the sidebar first."
            st.info(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            with st.spinner("Searching policies and generating answer..."):
                try:
                    q_vec = embed_query(prompt)
                    results = st.session_state.vector_store.search(q_vec, top_k=4)
                    answer = generate_answer(prompt, results)
                    st.markdown(answer)
                    with st.expander("View Retrieved Policy Excerpts"):
                        for src in results:
                            st.markdown(
                                f"**{src['source']}** (Chunk {src['chunk_id']} · Score: `{src['score']:.2f}`)"
                            )
                            st.text(src["text"])
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": results}
                    )
                except Exception as e:
                    err_msg = f"Error generating response: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
