"""
rag.py — Retrieval and generation logic.
"""

import json
from pathlib import Path

import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL  = "gpt-4o-mini"
STORE_DIR   = Path("vectorstore")
INDEX_PATH  = STORE_DIR / "index.faiss"
META_PATH   = STORE_DIR / "metadata.json"

_index:  faiss.Index | None = None
_chunks: list[dict]          = []


def _load() -> None:
    global _index, _chunks
    if _index is not None:
        return
    if not INDEX_PATH.exists():
        raise FileNotFoundError("No vector store found. Run ingest.py first.")
    _index = faiss.read_index(str(INDEX_PATH))
    with open(META_PATH) as f:
        _chunks = json.load(f)["chunks"]


def _embed_query(text: str) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return np.array([resp.data[0].embedding], dtype=np.float32)


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Return top-k chunks most relevant to query."""
    _load()
    vec = _embed_query(query)
    distances, indices = _index.search(vec, k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        chunk = _chunks[idx]
        results.append({
            "source":  chunk["source"],
            "page":    chunk["page"],
            "chunk":   idx,
            "score":   float(dist),
            "text":    chunk["text"],
            "preview": chunk["text"][:200],
        })
    return results


def answer(query: str, k: int = 5, chat_history: list[dict] | None = None) -> dict:
    """Answer a question using retrieved context."""
    chunks = retrieve(query, k=k)
    context = "\n\n---\n\n".join(
        f"[{c['source']}, p.{c['page']}]\n{c['text']}" for c in chunks
    )
    system = (
        "You are a helpful study assistant. Answer the student's question using "
        "only the provided notes. If the answer isn't in the notes, say so. "
        "Be concise and clear. Cite the source file and page when relevant."
    )
    messages = [{"role": "system", "content": system}]
    if chat_history:
        messages.extend(chat_history[-6:])  # keep last 3 turns for context
    messages.append({
        "role": "user",
        "content": f"Notes:\n{context}\n\nQuestion: {query}",
    })

    resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages)
    return {
        "answer":  resp.choices[0].message.content,
        "sources": chunks,
    }


def generate_quiz(topic: str | None = None, n: int = 5) -> str:
    """Generate n practice questions from the indexed notes."""
    _load()
    query = topic if topic else "key concepts"
    chunks = retrieve(query, k=8)
    context = "\n\n---\n\n".join(c["text"] for c in chunks)
    prompt = (
        f"Generate {n} practice questions based on the following study notes"
        + (f" focused on the topic: {topic}." if topic else ".")
        + " For each question provide the answer beneath it. "
        + "Format as:\n**Q1.** ...\n**A1.** ...\n\n"
        + f"Notes:\n{context}"
    )
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content
