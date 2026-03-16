"""
config.py
---------
Central configuration loaded from the .env file.
All other modules import from here — never hard-code values elsewhere.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Endee ──────────────────────────────────────────────────────────────────
ENDEE_BASE_URL: str = os.getenv("ENDEE_BASE_URL", "http://localhost:8080/api/v1")
ENDEE_AUTH_TOKEN: str = os.getenv("ENDEE_AUTH_TOKEN", "")

# ── LLM ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY: str   = os.getenv("GROQ_API_KEY", "")

# ── Index ──────────────────────────────────────────────────────────────────
INDEX_NAME: str = os.getenv("INDEX_NAME", "pdf_rag_index")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", 384))

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 50))

# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", 5))