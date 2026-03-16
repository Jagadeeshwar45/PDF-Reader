"""
query.py
--------
Interactive command-line interface for the PDF RAG system.

Usage:
    # Interactive REPL
    python query.py

    # Single one-shot question
    python query.py --question "What is the main conclusion of this document?"

    # Show retrieved source chunks alongside the answer
    python query.py --show-sources
"""

import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich import box

from rag import RAGEngine, RAGResponse
import config

console = Console()


def display_response(response: RAGResponse, show_sources: bool) -> None:
    """Pretty-print a RAGResponse to the terminal."""
    # Answer panel
    console.print(Panel(
        f"[white]{response.answer}[/white]",
        title="[bold green]🤖 Answer[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    if show_sources and response.retrieved_chunks:
        console.print()
        table = Table(
            title="📚 Retrieved Chunks from Endee",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold cyan",
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Chunk ID", style="yellow", width=14)
        table.add_column("Similarity", justify="center", width=10)
        table.add_column("Excerpt (first 200 chars)", style="white")

        for i, chunk in enumerate(response.retrieved_chunks, 1):
            table.add_row(
                str(i),
                chunk.chunk_id,
                f"[bold]{chunk.similarity:.4f}[/bold]",
                chunk.text[:200] + ("…" if len(chunk.text) > 200 else ""),
            )
        console.print(table)


def run_repl(engine: RAGEngine, show_sources: bool) -> None:
    """Start an interactive Q&A session."""
    console.print(Panel(
        f"[bold cyan]PDF RAG Search — powered by Endee Vector Database[/bold cyan]\n"
        f"[dim]Index: [yellow]{config.INDEX_NAME}[/yellow]  |  "
        f"Top-K: [yellow]{config.TOP_K}[/yellow]  |  "
        f"Embedding: [yellow]{config.EMBEDDING_MODEL}[/yellow][/dim]\n\n"
        f"Type your question and press Enter. Type [bold]exit[/bold] or [bold]quit[/bold] to stop.",
        border_style="cyan",
    ))

    while True:
        console.print()
        try:
            question = console.input("[bold yellow]❓ Your question:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        console.print(Rule(style="dim"))
        console.print("[dim]🔍 Searching Endee for relevant context...[/dim]")

        try:
            response = engine.answer(question)
            display_response(response, show_sources)
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")


def run_once(engine: RAGEngine, question: str, show_sources: bool) -> None:
    """Answer a single question and exit."""
    console.print(f"[dim]Question:[/dim] [bold]{question}[/bold]")
    console.print(Rule(style="dim"))
    response = engine.answer(question)
    display_response(response, show_sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the PDF RAG system via CLI.")
    parser.add_argument("--question", "-q", type=str, default=None,
                        help="Ask a single question (non-interactive mode)")
    parser.add_argument("--show-sources", action="store_true",
                        help="Display retrieved document chunks alongside the answer")
    args = parser.parse_args()

    console.print("[dim]Loading RAG engine...[/dim]")
    engine = RAGEngine()
    console.print("[green]✓[/green] Engine ready.\n")

    if args.question:
        run_once(engine, args.question, args.show_sources)
    else:
        run_repl(engine, args.show_sources)
