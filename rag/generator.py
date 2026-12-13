import os
from typing import Dict, List
from openai import OpenAI

CHAT_MODEL = "gemini-3.8-flash"

SYSTEM_PROMPT = """You are a precise Customer Support & SLA Knowledge Assistant.
Answer the user's question using ONLY the provided policy excerpts below.
Rules:
1. Cite every factual claim inline using the source name and chunk ID, like [returns_and_sla.md, Chunk 1].
2. If the provided context does not contain enough information to answer confidently, say: "I couldn't find enough information in the uploaded policy documents to answer that."
3. Do not invent policy rules, SLA timelines, or refund exceptions.
4. Keep answers clear, structured, and concise."""


def _get_client() -> OpenAI:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def generate_grounded_answer(query: str, retrieved_chunks: List[Dict]) -> str:
    """Generate a grounded answer with inline citations from retrieved chunks."""
    if not retrieved_chunks:
        return "I couldn't find any relevant sections in the uploaded policy documents."

    context_blocks = []
    for item in retrieved_chunks:
        source = item.get("source", "policy_doc")
        chunk_id = item.get("chunk_id", 0)
        header = f"[{source}, Chunk {chunk_id}]"
        context_blocks.append(f"{header}\n{item['text']}")

    context_text = "\n\n---\n\n".join(context_blocks)

    client = _get_client()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Policy Excerpts:\n{context_text}\n\nQuestion: {query}",
            },
        ],
    )
    return response.choices[0].message.content or ""
