import os
from typing import Dict

from google import genai
from rag.store import PolicyStore


SAMPLE_DOCS: Dict[str, str] = {
    "sla_guidelines.md": """# Service Level Agreement (SLA) Guidelines
- Priority 1 (Service Down / Security Issue): First response within 15 minutes (24/7), target resolution in 4 hours, updates every 30 minutes.
- Priority 2 (Major Feature Impaired): First response within 1 business hour, target resolution in 8 business hours.
- Priority 3 (Minor Bug / Standard Ticket): First response within 4 business hours, target resolution in 2 business days.
- Priority 4 (General Question / Feature Request): First response within 1 business day, target resolution in 5 business days.
- Escalations: Priority 1 tickets unanswered after 10 minutes escalate to the on-call lead. Billing disputes above $500 go to Tier-2 Billing within 2 business hours.""",
    "refunds_and_returns.md": """# Refunds, Credits & Returns Policy
- Annual Plans: Full refund available within 14 days of purchase if fewer than 1,000 API requests were made.
- Monthly Plans: Non-refundable once billed for the month; auto-renewal can be canceled anytime before renewal.
- Uptime Credits: If monthly uptime falls below 99.9%, customers may request a 10% credit within 30 days.
- Hardware Returns: Defective items can be returned within 30 days for replacement or refund. Non-defective opened items returned within 14 days in original packaging have a 15% restocking fee.""",
}


class SupportAssistant:
    """RAG assistant that answers customer support and SLA questions using retrieved policy chunks."""

    SYSTEM_PROMPT = """You are a helpful Customer Support & SLA Knowledge Assistant for support agents.
Follow these rules strictly:
1. Base your answer ONLY on the provided policy excerpts.
2. Include inline citations like [sla_guidelines.md, Chunk 0] for facts you use.
3. If the answer is not clearly in the excerpts, say: "I don't know based on the loaded policy documents."
4. Keep responses clear, accurate, and concise."""

    def __init__(self, store: PolicyStore, model: str = "gemini-3.5-flash-lite") -> None:
        self.store = store
        self.model = model

    def load_sample_docs(self) -> None:
        """Load built-in policy documents into the store."""
        for name, text in SAMPLE_DOCS.items():
            self.store.add_text(name, text)

    def ask(self, question: str, top_k: int = 4) -> Dict:
        """Retrieve relevant policy chunks and generate a grounded answer."""
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in Streamlit Secrets.")

        if not self.store.chunks:
            return {
                "answer": "No policy documents are loaded yet. Upload a file or load sample policies first.",
                "sources": [],
            }

        matches = self.store.search(question, top_k=top_k)
        context = "\n\n---\n\n".join(
            f"[{m['source']}, Chunk {m['chunk_id']}]\n{m['content']}" for m in matches
        )

        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"Policy Excerpts:\n{context}\n\n"
            f"Question: {question}"
        )

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        answer = (response.text or "").strip() or "I don't know based on the loaded policy documents."

        return {
            "answer": answer,
            "sources": matches,
        }
