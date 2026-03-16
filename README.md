# 🔍 PDF RAG Search — Powered by Endee Vector Database

> Ask natural-language questions to any PDF document using semantic search and a large language model.  
> Built with **Endee** (vector DB) · **SentenceTransformers** (embeddings) · **Google Gemini** (LLM) · **Streamlit** (UI)

---

## 📌 Problem Statement

Traditional keyword search is fundamentally limited — it matches exact words, not meaning.

If a PDF says *"potential liabilities include unforeseen market conditions"*, a keyword search for **"financial risks"** returns nothing. A user searching a research paper for **"what causes neural networks to overfit?"** won't find the paragraph that discusses *"excessive model capacity relative to training data"*.

This project solves that by converting document text into **dense vector embeddings** and storing them in **Endee**, a high-performance vector database. When a user asks a question, it is embedded the same way, and Endee retrieves the most semantically similar chunks using **approximate nearest-neighbour (ANN) search**. These retrieved chunks are fed to **Google Gemini** as grounded context, producing accurate, citation-aware answers.

---

## 🏗️ System Design

```
                         ┌─────────────────────────────────┐
                         │         INGESTION PIPELINE       │
                         │                                  │
  PDF File               │  pypdf → text chunks             │
  ──────────►  ingest.py │  → SentenceTransformer (MiniLM)  │──► Endee Index
                         │  → 384-dim float vectors          │    (cosine, INT8)
                         └─────────────────────────────────┘

                         ┌─────────────────────────────────┐
                         │           QUERY PIPELINE         │
                         │                                  │
  User Question          │  SentenceTransformer (MiniLM)    │
  ──────────►  rag.py    │  → query vector                  │──► Endee ANN search
                         │  → top-K relevant chunks          │    (HNSW, ef=128)
                         │  → Gemini prompt with context     │
                         └──────────────────┬──────────────┘
                                            │
                                            ▼
                                     Grounded Answer
```

### Why Endee?

| Requirement | How Endee Delivers |
|---|---|
| Fast ANN search | HNSW indexing with AVX2/NEON SIMD acceleration |
| Memory efficiency | INT8 vector quantisation (4× smaller than float32) |
| Metadata filtering | Filter by source filename across multiple PDFs |
| Simple API | Python SDK with `create_index`, `upsert`, `query` |
| Local deployment | Docker Compose, no cloud account needed |

---

## 📁 Project Structure

```
pdf-rag-endee/
│
├── docker-compose.yml   # Runs Endee vector DB on port 8080
├── requirements.txt     # Python dependencies
├── .env.example         # Template for environment variables
│
├── config.py            # Centralised config loaded from .env
├── ingest.py            # PDF → chunks → embeddings → Endee
├── rag.py               # Core RAG engine (retrieval + generation)
├── query.py             # Interactive CLI interface
└── app.py               # Streamlit web UI
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- Docker + Docker Compose
- A free Google Gemini API key → [Get one here](https://aistudio.google.com/app/apikey)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-username>/pdf-rag-endee.git
cd pdf-rag-endee
```

### Step 2 — Start Endee with Docker

```bash
docker compose up -d
```

Verify it's running:
```bash
curl http://localhost:8080/api/v1/index/list
# Expected: {"indexes": []}
```

You can also open **http://localhost:8080** in your browser to see the Endee dashboard.

### Step 3 — Install Python Dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key:

```env
GEMINI_API_KEY=your_actual_key_here
```

All other defaults work out of the box for a local Docker setup.

---

## 🚀 Usage

### Option A — Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Open **http://localhost:8501**, upload a PDF from the sidebar, and start asking questions.

![Streamlit UI screenshot](docs/screenshot.png)

---

### Option B — Command Line

**Step 1: Ingest a PDF**

```bash
python ingest.py --pdf path/to/your/document.pdf
```

Use `--reset` to drop and rebuild the index:

```bash
python ingest.py --pdf document.pdf --reset
```

Example output:
```
📄 Reading PDF: document.pdf
✓ Extracted 42,831 characters from 18 pages
✓ Split into 102 chunks (size=500, overlap=50)
✓ Model loaded.
⚡ Generating embeddings...
📤 Upserting vectors into Endee...
✅ Ingestion complete! 102 vectors stored in Endee index 'pdf_rag_index'.
```

**Step 2: Ask Questions (Interactive REPL)**

```bash
python query.py
```

```bash
python query.py --show-sources     # also shows retrieved chunks
```

**Step 3: Single Question (Non-interactive)**

```bash
python query.py --question "What are the key findings?" --show-sources
```

---

## 🔬 How Endee is Used

### 1. Index Creation

```python
client.create_index(
    name="pdf_rag_index",
    dimension=384,           # matches all-MiniLM-L6-v2 output size
    space_type="cosine",     # cosine similarity — ideal for text embeddings
    precision=Precision.INT8 # quantised storage: 4× smaller, ~1% accuracy loss
)
```

### 2. Upserting Vectors

Each text chunk is stored as a vector with metadata and a filter field:

```python
index.upsert([{
    "id": "chunk_00042",
    "vector": [0.021, -0.134, ...],   # 384-dimensional embedding
    "meta": {
        "text": "The model demonstrated...",
        "char_start": 21000,
        "source": "research_paper.pdf"
    },
    "filter": {"source": "research_paper.pdf"}   # enables per-document filtering
}])
```

### 3. Semantic Retrieval

```python
results = index.query(
    vector=question_embedding,   # embed the user's question the same way
    top_k=5,                     # retrieve 5 most similar chunks
    ef=128                       # HNSW search quality parameter
)
```

Endee uses **HNSW (Hierarchical Navigable Small World)** graphs for fast approximate nearest-neighbour search, achieving sub-millisecond retrieval even on large indexes.

---

## 📊 Performance Notes

| Metric | Value |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` (80MB, runs on CPU) |
| Vector dimensions | 384 |
| Precision | INT8 (quantised) |
| Similarity metric | Cosine |
| Typical query latency | < 5ms (Endee) + ~1s (Gemini) |
| Max index size | Up to 1B vectors on a single node (Endee spec) |

---

## 🛠️ Configuration Reference

All settings are controlled via `.env`:

| Variable | Default | Description |
|---|---|---|
| `ENDEE_BASE_URL` | `http://localhost:8080/api/v1` | Endee server address |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `INDEX_NAME` | `pdf_rag_index` | Endee index name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlapping characters between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve per query |

---

## 🧪 Example Questions to Try

After indexing a research paper or report, try:

- *"What is the main conclusion of this paper?"*
- *"What methodology was used in the study?"*
- *"List all limitations mentioned by the authors."*
- *"What datasets were used for evaluation?"*
- *"How does this approach compare to previous work?"*

---

## 📚 Tech Stack

| Component | Technology |
|---|---|
| Vector Database | [Endee](https://github.com/endee-io/endee) |
| Embeddings | [SentenceTransformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| LLM | [Google Gemini 1.5 Flash](https://ai.google.dev/) |
| PDF Parsing | [pypdf](https://pypdf.readthedocs.io/) |
| Web UI | [Streamlit](https://streamlit.io/) |
| Infrastructure | Docker Compose |

---

## 📝 License

MIT License — feel free to use and modify.
