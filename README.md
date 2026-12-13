# Customer Support & SLA Knowledge Assistant

A Streamlit web application for customer support agents to query internal SLAs, refund rules, and escalation policies with grounded answers and inline source citations.

## Features
- **Grounded RAG Pipeline:** Uses OpenAI embeddings (`text-embedding-3-small`) with in-memory cosine similarity search and chat completions (`gpt-4o-mini`) with strict context-only instructions.
- **Document Management:** Upload `.txt`, `.md`, or `.pdf` files, inspect active documents and chunk counts, remove files dynamically, or load the bundled sample policy document.
- **Source Citations & Chunk Inspector:** Displays inline citations and expandable retrieved chunks with similarity scores for every answer.

## Setup
1. Clone or open the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
