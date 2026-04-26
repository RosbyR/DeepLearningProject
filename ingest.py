"""
ingest.py — Parse PDFs, chunk text, embed, and save a FAISS index.

Usage:
    python ingest.py                        # indexes all PDFs in ./pdfs/
    python ingest.py path/to/file.pdf ...   # index specific files
"""

import json
import sys
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz
import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

CHUNK_SIZE   = 500   # tokens (approximated as words here)
CHUNK_OVERLAP = 50
EMBED_MODEL  = "text-embedding-3-small"
STORE_DIR    = Path("vectorstore")
INDEX_PATH   = STORE_DIR / "index.faiss"
META_PATH    = STORE_DIR / "metadata.json"


def extract_text(pdf_path: Path) -> list[dict]:
    """Return list of {page, text} dicts for every page in the PDF."""
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_pages(pages: list[dict], source: str) -> list[dict]:
    """Split pages into overlapping word-level chunks."""
    chunks = []
    words_buf, page_buf = [], []

    for p in pages:
        words = p["text"].split()
        for w in words:
            words_buf.append(w)
            page_buf.append(p["page"])
            if len(words_buf) >= CHUNK_SIZE:
                chunks.append({
                    "source": source,
                    "page":   page_buf[0],
                    "text":   " ".join(words_buf),
                })
                words_buf = words_buf[-CHUNK_OVERLAP:]
                page_buf  = page_buf[-CHUNK_OVERLAP:]

    if words_buf:
        chunks.append({
            "source": source,
            "page":   page_buf[0],
            "text":   " ".join(words_buf),
        })
    return chunks


def embed(texts: list[str]) -> np.ndarray:
    """Embed a list of strings; returns float32 array (N, dim)."""
    BATCH = 100
    vectors = []
    for i in range(0, len(texts), BATCH):
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts[i : i + BATCH],
        )
        vectors.extend([d.embedding for d in resp.data])
    return np.array(vectors, dtype=np.float32)


def load_existing() -> tuple[faiss.Index | None, list[dict]]:
    if INDEX_PATH.exists() and META_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH) as f:
            meta = json.load(f)
        return index, meta["chunks"]
    return None, []


def save(index: faiss.Index, chunks: list[dict]) -> None:
    STORE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "w") as f:
        json.dump({"chunks": chunks}, f)
    print(f"Saved {len(chunks)} chunks -> {STORE_DIR}/")


def ingest(pdf_paths: list[Path]) -> None:
    index, existing_chunks = load_existing()
    existing_sources = {c["source"] for c in existing_chunks}

    new_chunks: list[dict] = []
    for path in pdf_paths:
        if path.name in existing_sources:
            print(f"  skip (already indexed): {path.name}")
            continue
        print(f"  parsing: {path.name}")
        pages  = extract_text(path)
        chunks = chunk_pages(pages, source=path.name)
        new_chunks.extend(chunks)
        print(f"    -> {len(chunks)} chunks")

    if not new_chunks:
        print("Nothing new to index.")
        return

    print(f"Embedding {len(new_chunks)} chunks…")
    vectors = embed([c["text"] for c in new_chunks])

    dim = vectors.shape[1]
    if index is None:
        index = faiss.IndexFlatL2(dim)

    index.add(vectors)
    save(index, existing_chunks + new_chunks)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    else:
        pdf_dir = Path("pdfs")
        pdf_dir.mkdir(exist_ok=True)
        paths = list(pdf_dir.glob("*.pdf"))
        if not paths:
            print("No PDFs found in ./pdfs/ — add some PDFs and re-run.")
            sys.exit(0)

    print(f"Ingesting {len(paths)} PDF(s)…")
    ingest(paths)
