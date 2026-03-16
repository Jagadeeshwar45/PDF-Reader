"""
app.py
------
Streamlit web UI for the PDF RAG Search application.

Features:
  - Upload a PDF directly from the browser
  - Automatically ingests it into Endee on upload
  - Ask natural-language questions in a chat interface
  - Shows retrieved source chunks with similarity scores

Run with:
    streamlit run app.py
"""

import tempfile
import os
import time

import streamlit as st

# ── Patch Endee SDK bug before any endee code runs ─────────────────────────
try:
    import importlib, pkgutil, endee as _endee_pkg
    for _importer, _modname, _ispkg in pkgutil.walk_packages(
        path=_endee_pkg.__path__, prefix=_endee_pkg.__name__ + ".", onerror=lambda x: None
    ):
        try:
            _mod = importlib.import_module(_modname)
            _VI = getattr(_mod, "VectorItem", None)
            if _VI is not None and not hasattr(_VI, "get"):
                _VI.get = lambda self, key, default=None: getattr(self, key, default)
                break
        except Exception:
            continue
    # fallback: check index module
    import endee.index as _idx
    import inspect as _ins
    for _n, _o in _ins.getmembers(_idx):
        if _n == "VectorItem" and not hasattr(_o, "get"):
            _o.get = lambda self, key, default=None: getattr(self, key, default)
except Exception:
    pass

import config
from ingest import ingest
from rag import RAGEngine

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Search | Endee",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .source-card {
        background: #1e1e2e;
        border-left: 3px solid #7c3aed;
        border-radius: 4px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.85rem;
        color: #cdd6f4;
    }
    .similarity-badge {
        background: #7c3aed;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    .stChatMessage { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []        # chat history
if "engine" not in st.session_state:
    st.session_state.engine = None        # RAGEngine instance
if "ingested_file" not in st.session_state:
    st.session_state.ingested_file = None # filename of last successfully ingested PDF
if "ingestion_done" not in st.session_state:
    st.session_state.ingestion_done = False  # True while same file is loaded this session


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://endee.io/favicon.ico", width=32)
    st.title("PDF RAG Search")
    st.caption("Powered by **Endee Vector Database**")
    st.divider()

    st.subheader("📄 Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF to index",
        type=["pdf"],
        help="The PDF will be chunked, embedded, and stored in Endee.",
    )

    if uploaded_file is not None:
        is_new_file = uploaded_file.name != st.session_state.ingested_file
        
        if is_new_file:
            # Reset the done flag whenever a truly new file is detected
            st.session_state.ingestion_done = False

        if is_new_file and not st.session_state.ingestion_done:
            with st.spinner(f"Ingesting **{uploaded_file.name}** into Endee…"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    # reset=True only for a genuinely new file — ingest.py handles conflict safely
                    ingest(pdf_path=tmp_path, reset=True)
                    st.session_state.ingested_file = uploaded_file.name
                    st.session_state.ingestion_done = True
                    st.session_state.messages = []    # clear old chat
                    st.session_state.engine = None    # reload engine
                    st.success(f"✅ Ingested **{uploaded_file.name}**")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                finally:
                    os.unlink(tmp_path)
        else:
            st.info(f"✅ **{uploaded_file.name}** is already indexed.")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=10, value=config.TOP_K)
    show_sources = st.toggle("Show retrieved chunks", value=True)

    st.divider()
    st.caption(
        "📦 Vector DB: [Endee](https://endee.io)  \n"
        "🤖 LLM: Google Gemini 1.5 Flash  \n"
        "🔢 Embeddings: all-MiniLM-L6-v2"
    )


# ── Main area ──────────────────────────────────────────────────────────────
st.title("🔍 Ask Your PDF")

if st.session_state.ingested_file:
    st.caption(f"Indexed document: **{st.session_state.ingested_file}** | "
               f"Index: `{config.INDEX_NAME}`")
else:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# Lazy-load RAG engine (only after ingestion)
if st.session_state.engine is None:
    with st.spinner("Loading RAG engine…"):
        try:
            st.session_state.engine = RAGEngine()
        except ValueError as e:
            st.error(str(e))
            st.stop()

engine: RAGEngine = st.session_state.engine

# ── Chat history ───────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and msg.get("chunks"):
            with st.expander("📚 Retrieved source chunks from Endee"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="similarity-badge">#{i} sim={chunk.similarity:.4f}</span><br><br>'
                        f'{chunk.text[:300]}{"…" if len(chunk.text) > 300 else ""}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# ── Chat input ─────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your PDF…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching Endee and generating answer…"):
            start = time.time()
            response = engine.answer(prompt, top_k=top_k)
            elapsed = time.time() - start

        st.markdown(response.answer)
        st.caption(f"⏱ {elapsed:.2f}s  |  retrieved {len(response.retrieved_chunks)} chunks")

        if show_sources and response.retrieved_chunks:
            with st.expander("📚 Retrieved source chunks from Endee"):
                for i, chunk in enumerate(response.retrieved_chunks, 1):
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="similarity-badge">#{i} sim={chunk.similarity:.4f}</span><br><br>'
                        f'{chunk.text[:300]}{"…" if len(chunk.text) > 300 else ""}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response.answer,
        "chunks": response.retrieved_chunks,
    })