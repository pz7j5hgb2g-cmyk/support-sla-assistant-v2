from pathlib import Path
from typing import Any, Dict, List
import streamlit as st

from config import load_config
from rag.pipeline import RAGPipeline

SAMPLE_DOC_PATH = Path(__file__).resolve().parent / "data" / "sample_docs" / "returns_and_sla.md"


def _get_secret_key() -> str | None:
    """Safely read OPENAI_API_KEY from Streamlit secrets if present."""
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return str(st.secrets["OPENAI_API_KEY"])
    except Exception:
        return None
    return None


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploaded_signatures" not in st.session_state:
        st.session_state.uploaded_signatures = set()
    if "sample_loaded" not in st.session_state:
        st.session_state.sample_loaded = False


def _render_citations(citations: List[Dict[str, Any]]) -> None:
    if not citations:
        return
    formatted = ", ".join(
        f"[{c['index']}] {c['source']} (chunk {c['chunk_id']}, score {c['score']:.2f})"
        for c in citations
    )
    st.caption(f"Sources: {formatted}")


def _render_chunks(chunks: List[Dict[str, Any]]) -> None:
    if not chunks:
        return
    with st.expander("Retrieved Context Chunks"):
        for item in chunks:
            st.markdown(
                f"**[{item['index']}] {item['source']}** — Chunk `{item['chunk_id']}` "
                f"| Similarity: `{item['score']:.3f}`"
            )
            st.text(item["text"])
            st.divider()


def main() -> None:
    st.set_page_config(
        page_title="Customer Support & SLA Knowledge Assistant",
        page_icon="🛡️",
        layout="wide",
    )
    _init_state()

    cfg = load_config(secret_key_fallback=_get_secret_key())

    if "pipeline" not in st.session_state or st.session_state.get("pipeline_models") != (
        cfg.chat_model,
        cfg.embed_model,
    ):
        st.session_state.pipeline = RAGPipeline(
            chat_model=cfg.chat_model,
            embed_model=cfg.embed_model,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            top_k=cfg.top_k,
            request_timeout=cfg.request_timeout,
        )
        st.session_state.pipeline_models = (cfg.chat_model, cfg.embed_model)

    pipeline: RAGPipeline = st.session_state.pipeline

    st.title("Customer Support & SLA Knowledge Assistant")
    st.caption(
        "Ask policy, SLA, refund, and escalation questions grounded in your uploaded support documentation."
    )

    with st.sidebar:
        st.header("Knowledge Base")

        if not cfg.openai_api_key:
            st.warning(
                "Missing `OPENAI_API_KEY`. Set it in your environment, `.env` file, or Streamlit Secrets before indexing or querying."
            )

        if SAMPLE_DOC_PATH.exists() and not st.session_state.sample_loaded:
            if st.button("Load Sample Policy Doc", use_container_width=True):
                if not cfg.openai_api_key:
                    st.error("Please configure `OPENAI_API_KEY` first.")
                else:
                    try:
                        with st.spinner("Indexing sample policy document..."):
                            sample_bytes = SAMPLE_DOC_PATH.read_bytes()
                            chunks_added = pipeline.ingest_file(
                                file_name=SAMPLE_DOC_PATH.name,
                                file_bytes=sample_bytes,
                                api_key=cfg.openai_api_key,
                            )
                        st.session_state.sample_loaded = True
                        st.success(f"Indexed `{SAMPLE_DOC_PATH.name}` ({chunks_added} chunks).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to index sample doc: {exc}")

        uploaded_files = st.file_uploader(
            "Upload support docs (.txt, .md, .pdf)",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for up_file in uploaded_files:
                raw_bytes = up_file.getvalue()
                sig = (up_file.name, len(raw_bytes), hash(raw_bytes))
                if sig not in st.session_state.uploaded_signatures:
                    if not cfg.openai_api_key:
                        st.error("Set `OPENAI_API_KEY` before uploading documents.")
                        break
                    try:
                        with st.spinner(f"Indexing {up_file.name}..."):
                            chunks_added = pipeline.ingest_file(
                                file_name=up_file.name,
                                file_bytes=raw_bytes,
                                api_key=cfg.openai_api_key,
                            )
                        st.session_state.uploaded_signatures.add(sig)
                        st.success(f"Indexed `{up_file.name}` ({chunks_added} chunks).")
                    except Exception as exc:
                        st.error(f"Error indexing `{up_file.name}`: {exc}")

        st.divider()
        st.subheader("Active Documents")
        doc_summary = pipeline.list_documents()
        if not doc_summary:
            st.info("No documents indexed yet. Load the sample doc or upload files above.")
        else:
            for doc in doc_summary:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**{doc['source']}**")
                    st.caption(f"{doc['chunks']} chunks")
                with col2:
                    if st.button("Remove", key=f"remove_{doc['source']}"):
                        pipeline.remove_document(doc["source"])
                        if doc["source"] == SAMPLE_DOC_PATH.name:
                            st.session_state.sample_loaded = False
                        st.rerun()

        st.divider()
        st.caption(f"Chat model: `{cfg.chat_model}` | Embeddings: `{cfg.embed_model}`")
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations", []))
                _render_chunks(msg.get("chunks", []))

    prompt = st.chat_input("Ask about SLA response times, refund eligibility, or escalations...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not cfg.openai_api_key:
                reply = "Please configure `OPENAI_API_KEY` before asking questions."
                st.warning(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "citations": [], "chunks": []}
                )
            elif pipeline.chunk_count == 0:
                reply = (
                    "No policy documents are currently indexed. Please load the sample policy "
                    "document or upload `.txt`, `.md`, or `.pdf` files in the sidebar first."
                )
                st.info(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "citations": [], "chunks": []}
                )
            else:
                try:
                    with st.spinner("Searching knowledge base and generating grounded response..."):
                        result = pipeline.answer_question(
                            question=prompt,
                            api_key=cfg.openai_api_key,
                        )
                    st.markdown(result["answer"])
                    _render_citations(result["citations"])
                    _render_chunks(result["chunks"])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "citations": result["citations"],
                            "chunks": result["chunks"],
                        }
                    )
                except Exception as exc:
                    err_msg = f"Unable to complete request: {exc}"
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg, "citations": [], "chunks": []}
                    )


if __name__ == "__main__":
    main()
