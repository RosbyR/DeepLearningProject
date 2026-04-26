"""
app.py — Streamlit UI for the RAG Study Buddy.
Run with:
    streamlit run app.py
"""

import json
import subprocess
import tempfile
from pathlib import Path

import streamlit as st
from rag import answer, generate_quiz

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Study Buddy",
    page_icon="📚",
    layout="wide",
)

STORE_DIR = Path("vectorstore")
PDF_DIR   = Path("pdfs")
PDF_DIR.mkdir(exist_ok=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 Study Buddy")
    st.caption("RAG-powered study assistant")

    # PDF upload
    uploaded = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True
    )
    if uploaded:
        saved_paths = []
        for uf in uploaded:
            dest = PDF_DIR / uf.name
            dest.write_bytes(uf.read())
            saved_paths.append(str(dest))
        if st.button("Index PDFs", type="primary"):
            with st.spinner("Indexing…"):
                result = subprocess.run(
                    ["python", "ingest.py"] + saved_paths,
                    capture_output=True, text=True,
                )
            if result.returncode == 0:
                st.success("Indexed! Reload to see updated sources.")
                st.code(result.stdout)
            else:
                st.error("Ingestion failed.")
                st.code(result.stderr)

    st.divider()

    # Show indexed sources
    meta_path = STORE_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        chunks  = meta["chunks"]
        sources = sorted(set(c["source"] for c in chunks))
        st.success(f"**{len(chunks)} chunks** indexed")
        st.markdown("**Loaded notes:**")
        for s in sources:
            st.markdown(f"- {s}")
    else:
        st.warning("No notes indexed yet.\nUpload PDFs above and click **Index PDFs**.")

    st.divider()
    mode  = st.radio("Mode", ["💬 Chat", "🧠 Quiz me"])
    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, 5)

# ── Chat mode ─────────────────────────────────────────────────────────────────
if mode == "💬 Chat":
    st.header("Ask about your notes")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📄 Sources", expanded=False):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{s['source']}** — p.{s['page']} "
                            f"*(score: {s['score']:.2f})*"
                        )
                        st.caption(s["preview"] + "…")

    if query := st.chat_input("Ask a question about your notes…"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching notes…"):
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                result = answer(query, k=top_k, chat_history=history)

            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander("📄 Sources", expanded=False):
                    for s in result["sources"]:
                        st.markdown(
                            f"**{s['source']}** — p.{s['page']} "
                            f"*(score: {s['score']:.2f})*"
                        )
                        st.caption(s["preview"] + "…")

        st.session_state.messages.append({
            "role":    "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })

    if st.session_state.messages:
        if st.button("Clear chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()

# ── Quiz mode ─────────────────────────────────────────────────────────────────
else:
    st.header("🧠 Practice Quiz")
    st.caption("Generate questions from your notes")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input(
            "Topic (optional)",
            placeholder="e.g. gradient descent, attention mechanism",
        )
    with col2:
        n_questions = st.selectbox("# Questions", [3, 5, 10], index=0)

    if st.button("Generate quiz", type="primary"):
        with st.spinner("Generating questions from your notes…"):
            quiz = generate_quiz(topic=topic or None, n=n_questions)
        st.markdown(quiz)
