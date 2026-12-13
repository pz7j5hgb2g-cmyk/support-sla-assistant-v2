from typing import Any, Dict, List
from openai import OpenAI

SYSTEM_PROMPT = """You are a precise Customer Support & SLA Knowledge Assistant.
Answer questions strictly using the provided context chunks.
Rules:
1. Rely only on facts explicitly supported by the provided context chunks.
2. If the context does not contain enough information to answer accurately, state clearly that the provided documents do not cover it rather than guessing.
3. Cite supporting chunks inline using bracketed numbers like [1], [2] matching the numbered context blocks.
4. Keep responses concise, structured, and actionable for support agents."""


def build_context_block(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunk dictionaries into a numbered context prompt block."""
    blocks: List[str] = []
    for item in retrieved_chunks:
        blocks.append(
            f"[{item['index']}] Source: {item['source']} (Chunk {item['chunk_id']}, "
            f"Similarity: {item['score']:.3f})\n{item['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout: float = 30.0,
) -> str:
    """Generate a grounded response using OpenAI chat completions and retrieved context."""
    if not api_key:
        raise ValueError("OpenAI API key is required to generate an answer.")
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    context_text = build_context_block(retrieved_chunks)
    user_prompt = (
        f"Context Chunks:\n{context_text}\n\n"
        f"Support Agent Question:\n{question.strip()}"
    )

    client = OpenAI(api_key=api_key, timeout=timeout)
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content if response.choices else ""
    return (content or "").strip() or "No response content was returned by the model."
