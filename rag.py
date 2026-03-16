"""
rag.py
------
Core RAG (Retrieval-Augmented Generation) engine.

Pipeline:
    1. Embed the user's question using SentenceTransformers
    2. Query Endee vector DB for the top-K semantically similar chunks
    3. Build a prompt with retrieved context
    4. Send to Groq (Llama 3) to generate a grounded answer

Both query.py (CLI) and app.py (Streamlit UI) import from this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from sentence_transformers import SentenceTransformer

import config


# ── Data types ─────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """A single chunk returned from Endee with its similarity score."""
    chunk_id: str
    text: str
    similarity: float
    source: str


@dataclass
class RAGResponse:
    """Full response from the RAG pipeline."""
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]


# ── RAG Engine ─────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Retrieval-Augmented Generation engine backed by Endee vector database
    and Groq (Llama 3) as the language model.
    """

    def __init__(self):
        # Embedding model (runs locally, no API key needed)
        self._embed_model = SentenceTransformer(config.EMBEDDING_MODEL)

        # Endee SDK client (SDK is patched via fix_sdk.py)
        from endee import Endee as _Endee
        _client = _Endee(config.ENDEE_AUTH_TOKEN or None)
        _client.set_base_url(config.ENDEE_BASE_URL)
        self._index = _client.get_index(name=config.INDEX_NAME)

        # LLM — Groq (primary, free & fast)
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set.\n"
                "Get a free key at: https://console.groq.com\n"
                "Then add it to your .env file: GROQ_API_KEY=gsk_..."
            )
        from groq import Groq
        self._groq = Groq(api_key=config.GROQ_API_KEY)
        self._model = "llama-3.1-8b-instant"  # free, fast, actively supported

    # ── Public API ─────────────────────────────────────────────────────────

    def answer(
        self,
        question: str,
        top_k: int = config.TOP_K,
        source_filter: Optional[str] = None,
    ) -> RAGResponse:
        """
        Answer a question using the RAG pipeline.

        Args:
            question:      The user's natural-language question
            top_k:         Number of context chunks to retrieve
            source_filter: Optional filename to restrict retrieval to one PDF

        Returns:
            RAGResponse with the generated answer and source chunks
        """
        # Step 1 — Embed the question
        q_vector = self._embed_model.encode(question).tolist()

        # Step 2 — Retrieve via SDK (SDK is patched, query works correctly)
        query_kwargs: dict = {"vector": q_vector, "top_k": top_k, "ef": 128}
        if source_filter:
            query_kwargs["filter"] = [{"source": {"$eq": source_filter}}]

        raw_results = self._index.query(**query_kwargs)
        chunks = self._parse_results(raw_results)

        if not chunks:
            return RAGResponse(
                question=question,
                answer="I could not find any relevant information in the document to answer your question.",
                retrieved_chunks=[],
            )

        # Step 3 — Build grounded prompt
        prompt = self._build_prompt(question, chunks)

        # Step 4 — Generate answer with Groq (Llama 3)
        completion = self._groq.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1024,
        )
        answer_text = completion.choices[0].message.content.strip()

        return RAGResponse(
            question=question,
            answer=answer_text,
            retrieved_chunks=chunks,
        )

    # ── Internal helpers ───────────────────────────────────────────────────

    def _parse_results(self, raw_results) -> List[RetrievedChunk]:
        """Convert raw Endee REST query results into typed RetrievedChunk objects.
        
        REST response uses 'metadata' (not 'meta').
        Result fields per docs: id, similarity, distance, metadata, norm, vector
        """
        chunks = []

        # raw_results may be a list directly, or wrapped in {"results": [...]}
        if isinstance(raw_results, dict):
            items = raw_results.get("results", raw_results.get("vectors", []))
        else:
            items = raw_results or []

        for item in items:
            if not isinstance(item, dict):
                continue

            chunk_id   = item.get("id", "")
            similarity = item.get("similarity", item.get("score", 0.0))

            # REST API returns 'metadata'; Python SDK uses 'meta'
            meta = item.get("metadata") or item.get("meta") or {}

            if isinstance(meta, dict):
                text   = meta.get("text", "")
                source = meta.get("source", "unknown")
            else:
                text   = getattr(meta, "text", "")
                source = getattr(meta, "source", "unknown")

            if not text:
                continue

            chunks.append(RetrievedChunk(
                chunk_id=str(chunk_id),
                text=str(text),
                similarity=float(similarity),
                source=str(source),
            ))
        return chunks

    def _build_prompt(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """
        Construct the RAG prompt.
        Instructs Gemini to answer ONLY from the provided context,
        preventing hallucinations about information not in the PDF.
        """
        context_blocks = "\n\n---\n\n".join(
            f"[Chunk {i+1} | similarity={c.similarity:.3f}]\n{c.text}"
            for i, c in enumerate(chunks)
        )

        return f"""You are a helpful assistant that answers questions strictly based on the document excerpts provided below.

RULES:
- Answer ONLY using information found in the context.
- If the context does not contain enough information, say: "The document does not clearly address this question."
- Be concise but complete. Use bullet points when listing multiple items.
- Do NOT make up facts or use external knowledge.

=== DOCUMENT CONTEXT ===
{context_blocks}
=== END OF CONTEXT ===

QUESTION: {question}

ANSWER:"""