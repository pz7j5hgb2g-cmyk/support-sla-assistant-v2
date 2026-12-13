import os
import streamlit as st

from rag.assistant import SupportAssistant
from rag.store import PolicyStore

st.set_page_config(
    page_title="Customer Support & SLA Assistant",
    page_icon="🎧",
    layout="wide",
)

if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

if "store" not in st.session_state or "assistant" not in st.session_state:
    store = PolicyStore(chunk_size=600, overlap=100)
    assistant = SupportAssistant(store=store)
    assistant.load_sample_docs()
    st.session_state.store = store
    st.session_state.assistant = assistant

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🎧 Customer Support & SLA Policy Assistant")
st.write(
    "Helps support agents quickly look up SLA response times, escalation rules, and refund policies "
    "with source citations from loaded policy documents."
)

with st.sidebar:
    st.header("Documents")
    if not os.environ.get("GEMINI_API_KEY"):
        st.warning("Add `GEMINI_API_KEY` in Streamlit Secrets to enable answers.")

    uploads = st.file_uploader(
        "Upload policy files (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploads:
        for uploaded in uploads:
            if uploaded.name not in st.session_state.store.documents:
                try:
                    added = st.session_state.store.add_document(uploaded.name, uploaded.read())
                    st.success(f"Added `{uploaded.name}` ({added} chunks)")
                except Exception as exc:
                    st.error(f"Error loading `{uploaded.name}`: {exc}")

    st.subheader("Active Documents")
    for doc in st.session_state.store.documents:
        st.markdown(f"- `{doc}`")
    st.caption(f"Indexed chunks: {len(st.session_state.store.chunks)}")

    top_k = st.slider("Top-K chunks retrieved", min_value=1, max_value=6, value=4)

    if st.button("Reset & Reload Sample Docs", use_container_width=True):
        store = PolicyStore(chunk_size=600, overlap=100)
        assistant = SupportAssistant(store=store)
        assistant.load_sample_docs()
        st.session_state.store = store
        st.session_state.assistant = assistant
        st.session_state.messages = []
        st.rerun()

st.markdown("**Sample questions:**")
c1, c2, c3 = st.columns(3)
quick_question = None
if c1.button("Priority 1 SLA?", use_container_width=True):
    quick_question = "What is the response and resolution SLA for a Priority 1 issue?"
if c2.button("Annual plan refund?", use_container_width=True):
    quick_question = "Under what conditions can a customer get a refund on an annual plan?"
if c3.button("Billing escalation?", use_container_width=True):
    quick_question = "When does a billing dispute escalate to Tier-2 Billing?"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** · Chunk {s['chunk_id']} · Score `{s['score']:.2f}`")
                    st.text(s["content"])

typed_question = st.chat_input("Ask a question about SLAs, escalations, or refunds...")
question = quick_question or typed_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching policies and generating response..."):
            try:
                out = st.session_state.assistant.ask(question, top_k=top_k)
                st.markdown(out["answer"])
                if out["sources"]:
                    with st.expander("Retrieved Sources"):
                        for s in out["sources"]:
                            st.markdown(f"**{s['source']}** · Chunk {s['chunk_id']} · Score `{s['score']:.2f}`")
                            st.text(s["content"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": out["answer"], "sources": out["sources"]}
                )
            except Exception as exc:
                err = f"Error: {exc}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
