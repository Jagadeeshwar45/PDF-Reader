"""
ingest.py
---------
Reads a PDF file, splits it into overlapping text chunks, generates
dense vector embeddings using SentenceTransformers, and upserts them
into an Endee vector database index.

Usage:
    python ingest.py --pdf path/to/document.pdf [--reset]

Flags:
    --pdf    Path to the PDF file to ingest (required)
    --reset  Drop and recreate the index before ingesting (optional)
"""

import argparse
import sys
import types
from typing import List, Dict, Any

import pypdf
from sentence_transformers import SentenceTransformer
from endee import Endee, Precision
from rich.console import Console
from rich.progress import track

import config

console = Console()

# ── Monkey-patch SDK bug (endee/index.py line 350) ─────────────────────────
# The SDK calls .get() on VectorItem (a Pydantic model) which doesn't have it.
# We find VectorItem wherever it lives and add .get() to it.
def _apply_sdk_patch():
    import importlib, pkgutil, endee as _endee_pkg

    # Strategy 1: search all submodules of endee for VectorItem
    for _importer, _modname, _ispkg in pkgutil.walk_packages(
        path=_endee_pkg.__path__,
        prefix=_endee_pkg.__name__ + ".",
        onerror=lambda x: None,
    ):
        try:
            _mod = importlib.import_module(_modname)
            _VI = getattr(_mod, "VectorItem", None)
            if _VI is not None and not hasattr(_VI, "get"):
                _VI.get = lambda self, key, default=None: getattr(self, key, default)
                console.print(f"[dim]✓ Patched VectorItem in {_modname}[/dim]")
                return True
        except Exception:
            continue

    # Strategy 2: find it from the index module directly
    try:
        import endee.index as _idx_mod
        import inspect
        for _name, _obj in inspect.getmembers(_idx_mod):
            if _name == "VectorItem" and not hasattr(_obj, "get"):
                _obj.get = lambda self, key, default=None: getattr(self, key, default)
                console.print(f"[dim]✓ Patched VectorItem via index module[/dim]")
                return True
    except Exception:
        pass

    console.print("[yellow]⚠ Could not locate VectorItem to patch[/yellow]")
    return False

_apply_sdk_patch()


# ── Helpers ────────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    console.print(f"[cyan]📄 Reading PDF:[/cyan] {pdf_path}")
    reader = pypdf.PdfReader(pdf_path)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text.strip())
    full_text = "\n\n".join(pages_text)
    console.print(f"[green]✓[/green] Extracted {len(full_text):,} characters from {len(reader.pages)} pages")
    return full_text


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks.

    Args:
        text:       Full document text
        chunk_size: Max characters per chunk
        overlap:    Number of overlapping characters between consecutive chunks

    Returns:
        List of dicts with keys: chunk_id, text, char_start
    """
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text_str = text[start:end].strip()

        if chunk_text_str:  # skip blank chunks
            chunks.append({
                "chunk_id": f"chunk_{chunk_id:05d}",
                "text": chunk_text_str,
                "char_start": start,
            })
            chunk_id += 1

        start += chunk_size - overlap  # slide window with overlap

    console.print(f"[green]✓[/green] Split into {len(chunks)} chunks "
                  f"(size={chunk_size}, overlap={overlap})")
    return chunks


def get_or_create_index(client: Endee, reset: bool):
    """Create the Endee index, optionally resetting it first."""
    raw = client.list_indexes()
    # SDK may return list of strings OR list of dicts — handle both safely
    existing = []
    for idx in raw:
        if isinstance(idx, str):
            existing.append(idx)
        elif isinstance(idx, dict):
            existing.append(idx.get("name", ""))
        else:
            existing.append(str(idx))

    if config.INDEX_NAME in existing:
        if reset:
            console.print(f"[yellow]⚠ Dropping existing index '{config.INDEX_NAME}'...[/yellow]")
            try:
                client.delete_index(config.INDEX_NAME)
                console.print(f"[green]✓[/green] Old index deleted.")
            except Exception as e:
                console.print(f"[yellow]Warning during delete: {e}[/yellow]")
        else:
            console.print(f"[green]✓[/green] Index '{config.INDEX_NAME}' already exists — reusing it.")
            return client.get_index(name=config.INDEX_NAME)
    
    # Create fresh index — catch conflict in case of race condition
    console.print(f"[cyan]🗄  Creating index '{config.INDEX_NAME}' "
                  f"(dim={config.EMBEDDING_DIM}, cosine, INT8)...[/cyan]")
    try:
        client.create_index(
            name=config.INDEX_NAME,
            dimension=config.EMBEDDING_DIM,
            space_type="cosine",
            precision=Precision.INT8
        )
        console.print(f"[green]✓[/green] Index created.")
    except Exception as e:
        err = str(e).lower()
        if "conflict" in err or "already exists" in err or "exist" in err:
            console.print(f"[yellow]Index already exists (created by a parallel process) — reusing.[/yellow]")
        else:
            raise
    return client.get_index(name=config.INDEX_NAME)


# ── Main ───────────────────────────────────────────────────────────────────

def ingest(pdf_path: str, reset: bool = False) -> None:
    # 1. Connect to Endee
    client = Endee(config.ENDEE_AUTH_TOKEN or None)
    client.set_base_url(config.ENDEE_BASE_URL)

    # 2. Setup index
    index = get_or_create_index(client, reset)

    # 3. Extract and chunk text
    full_text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(full_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

    # 4. Load embedding model
    console.print(f"[cyan]🤖 Loading embedding model: {config.EMBEDDING_MODEL}[/cyan]")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    console.print("[green]✓[/green] Model loaded.")

    # 5. Embed all chunks in one batch (fast)
    console.print("[cyan]⚡ Generating embeddings...[/cyan]")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

    # 6. Upsert vectors into Endee in batches of 256
    console.print("[cyan]📤 Upserting vectors into Endee...[/cyan]")

    import inspect
    filename = pdf_path.replace("\\", "/").split("/")[-1]

    batch_size = 256
    total_upserted = 0

    for batch_start in track(range(0, len(chunks), batch_size), description="Upserting"):
        batch_chunks = chunks[batch_start: batch_start + batch_size]
        batch_vecs   = embeddings[batch_start: batch_start + batch_size]

        # Build plain dicts — the SDK's upsert(input_array) accepts a list of dicts
        # Use ONLY the fields documented: id, vector, meta, filter
        vectors = [
            {
                "id":     chunk["chunk_id"],
                "vector": vec.tolist(),
                "meta": {
                    "text":       chunk["text"],
                    "char_start": str(chunk["char_start"]),  # str avoids any type issues
                    "source":     filename,
                },
            }
            for chunk, vec in zip(batch_chunks, batch_vecs)
        ]

        try:
            index.upsert(vectors)
        except Exception as e:
            # Print the full traceback so we can see exactly which line inside the SDK fails
            import traceback
            console.print(f"[red]upsert error: {e}[/red]")
            console.print(f"[red]{traceback.format_exc()}[/red]")
            raise
        total_upserted += len(vectors)

    console.print(f"\n[bold green]✅ Ingestion complete![/bold green] "
                  f"{total_upserted} vectors stored in Endee index '{config.INDEX_NAME}'.")
    console.print("[dim]You can now run:[/dim] [bold]python query.py[/bold] "
                  "or [bold]streamlit run app.py[/bold]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into the Endee vector database.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--reset", action="store_true",
                        help="Drop and recreate the index before ingesting")
    args = parser.parse_args()

    ingest(pdf_path=args.pdf, reset=args.reset)