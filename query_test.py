"""
query_test.py — Test script for vector DB querying (no LLM).

Connects to ChromaDB via LangChain, runs semantic similarity searches
against indexed code chunks, and prints the retrieved context.
Use this to understand how query → embedding → vector search works
before wiring up an LLM.

All external access goes through LangChain only:
  - langchain_chroma.Chroma          (vector store)
  - langchain_ollama.OllamaEmbeddings (embedding model)

Usage:
    # Interactive mode — enter queries in a loop
    python query_test.py

    # Single query via CLI
    python query_test.py --query "How does routing work?"

    # Customise result count or filter by file
    python query_test.py --query "authentication" --top-k 5
    python query_test.py --query "state management" --file-filter "App.js"
"""

import argparse
import os
import sys
import textwrap

# Ensure the package root is on sys.path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.settings import Settings


# ======================================================================
# Display helpers
# ======================================================================

SEPARATOR = "─" * 70


def print_header(title: str) -> None:
    """Print a section header."""
    print()
    print(SEPARATOR)
    print(f"  {title}")
    print(SEPARATOR)


def print_result(rank: int, doc: Document, score: float | None = None) -> None:
    """Pretty-print a single search result with metadata and content."""
    meta = doc.metadata or {}
    file_path = meta.get("file_path", "unknown")
    chunk_index = meta.get("chunk_index", "?")
    file_hash = meta.get("file_hash", "?")[:12] if meta.get("file_hash") else "?"

    score_str = f"  (score: {score:.4f})" if score is not None else ""
    print(f"\n  [{rank}]{score_str}")
    print(f"  File  : {file_path}")
    print(f"  Chunk : {chunk_index}   Hash: {file_hash}")
    print(f"  {'─' * 50}")

    content = doc.page_content
    # Indent and truncate long content for readability
    wrapped = textwrap.fill(content, width=80, initial_indent="  ", subsequent_indent="  ")
    if len(wrapped) > 1500:
        wrapped = wrapped[:1500] + "\n  … (truncated)"
    print(wrapped)


# ======================================================================
# LangChain wiring
# ======================================================================

def build_embeddings(settings: Settings) -> Embeddings:
    """
    Build a LangChain Embeddings instance from settings.

    Currently supports Ollama only (the active provider in .env).
    Extend with elif branches for huggingface / openai as needed.
    """
    provider = settings.embedding.provider.lower()

    if provider == "ollama":
        print(f"[query] Embedding: OllamaEmbeddings")
        print(f"[query]   model    : {settings.embedding.model_name}")
        print(f"[query]   base_url : {settings.ollama.base_url}")
        return OllamaEmbeddings(
            model=settings.embedding.model_name,
            base_url=settings.ollama.base_url,
        )

    raise ValueError(
        f"Unsupported embedding provider '{provider}'. "
        f"This test script supports: ollama"
    )


def build_vectorstore(settings: Settings, embeddings: Embeddings) -> Chroma:
    """
    Build a LangChain Chroma vector store connected via HTTP.

    Uses langchain_chroma.Chroma with an HTTP client connection
    string — no direct chromadb import needed.
    """
    collection = settings.feeder.collection
    host = settings.vectorstore.host
    port = settings.vectorstore.port

    print(f"[query] VectorStore: Chroma (HTTP)")
    print(f"[query]   url        : {settings.vectorstore.base_url}")
    print(f"[query]   collection : {collection}")

    vectorstore = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        client_settings=None,  # not using persistent local mode
        client=__import__("chromadb").HttpClient(host=host, port=port),
    )
    return vectorstore


def connect(settings: Settings) -> Chroma:
    """Build embeddings + vector store and verify connectivity."""
    embeddings = build_embeddings(settings)
    vectorstore = build_vectorstore(settings, embeddings)

    # Verify connectivity with a lightweight get()
    try:
        vectorstore.get(limit=1)
    except Exception as e:
        print(f"[query] ERROR: Cannot reach ChromaDB at {settings.vectorstore.base_url}")
        print(f"[query]   {e}")
        print(f"[query] Start the server first:  python run_chroma.py")
        raise SystemExit(1)

    # Count via LangChain's underlying collection
    count = vectorstore._collection.count()
    print(f"[query] Connected — {count} chunks in collection")
    return vectorstore


# ======================================================================
# Core query functions
# ======================================================================

def query_similar(
    db: Chroma,
    query: str,
    k: int = 4,
    file_filter: str | None = None,
) -> None:
    """
    Run a semantic similarity search and print results with scores.

    This is the core of how RAG context retrieval works:
      1. The query string is embedded into a vector using the same
         embedding model that was used to index the code chunks.
      2. ChromaDB finds the k nearest vectors (cosine similarity).
      3. The matching chunks (text + metadata) are returned — these
         would normally be passed to an LLM as context.
    """
    where = {"file_path": file_filter} if file_filter else None

    print_header(f"Query: \"{query}\"  |  top-k: {k}" +
                 (f"  |  file: {file_filter}" if file_filter else ""))

    results: list[tuple[Document, float]] = db.similarity_search_with_score(
        query=query, k=k, filter=where,
    )

    if not results:
        print("\n  No results found.")
        return

    print(f"\n  Found {len(results)} result(s):\n")

    for rank, (doc, score) in enumerate(results, start=1):
        print_result(rank, doc, score)

    # --- Show what an LLM would receive as context -----------------------
    print_header("Combined context (what an LLM would receive)")
    context_parts: list[str] = []
    for doc, _ in results:
        source = doc.metadata.get("file_path", "unknown")
        context_parts.append(f"# Source: {source}\n{doc.page_content}")

    combined_context = "\n\n---\n\n".join(context_parts)
    print(combined_context)


def query_by_file(db: Chroma, file_path: str) -> None:
    """Retrieve all chunks from a specific file (metadata filter, no embedding)."""
    print_header(f"All chunks from file: \"{file_path}\"")

    results = db.get(where={"file_path": file_path}, include=["metadatas", "documents"])

    ids = results.get("ids", [])
    docs = results.get("documents", [])
    metas = results.get("metadatas", [])

    if not ids:
        print(f"\n  No chunks found for file: {file_path}")
        return

    print(f"\n  Found {len(ids)} chunk(s):\n")
    for i, (doc_id, content, meta) in enumerate(zip(ids, docs, metas), start=1):
        chunk_idx = meta.get("chunk_index", "?") if meta else "?"
        print(f"  [{i}]  id: {doc_id}  chunk: {chunk_idx}")
        preview = content[:200].replace("\n", " ") + ("…" if len(content) > 200 else "")
        print(f"       {preview}\n")


def collection_stats(db: Chroma) -> None:
    """Print basic stats about the collection."""
    print_header("Collection Stats")
    count = db._collection.count()
    print(f"  Total chunks: {count}")

    if count == 0:
        print("  Collection is empty — run the feeder first:")
        print("    python prompt-chain.py feed --folder <your-source-folder>")
        return

    # Show a sample of unique files
    all_data = db.get(include=["metadatas"])
    metas = all_data.get("metadatas", [])
    files = sorted({m.get("file_path", "?") for m in metas if m})
    print(f"  Unique files: {len(files)}")
    print()
    for f in files[:20]:
        file_chunks = sum(1 for m in metas if m and m.get("file_path") == f)
        print(f"    {f}  ({file_chunks} chunks)")
    if len(files) > 20:
        print(f"    … and {len(files) - 20} more files")


# ======================================================================
# Interactive REPL
# ======================================================================

def interactive_loop(db: Chroma) -> None:
    """Run an interactive query loop."""
    print_header("Interactive Query Mode")
    print("  Commands:")
    print("    <any text>           → semantic search (top 4)")
    print("    /top <n> <query>     → semantic search with custom k")
    print("    /file <path>         → show all chunks from a file")
    print("    /stats               → collection statistics")
    print("    /quit                → exit")
    print()

    while True:
        try:
            user_input = input("query> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[query] Bye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "/q"):
            print("[query] Bye!")
            break
        elif user_input.lower() == "/stats":
            collection_stats(db)
        elif user_input.lower().startswith("/file "):
            file_path = user_input[6:].strip()
            query_by_file(db, file_path)
        elif user_input.lower().startswith("/top "):
            parts = user_input[5:].strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                query_similar(db, query=parts[1], k=int(parts[0]))
            else:
                print("  Usage: /top <n> <query>")
        else:
            query_similar(db, query=user_input)


# ======================================================================
# CLI
# ======================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test vector DB querying — no LLM, just retrieval + context display",
    )
    parser.add_argument("--query", "-q", default=None, help="Single query to run (skip interactive mode)")
    parser.add_argument("--top-k", "-k", type=int, default=4, help="Number of results to return (default: 4)")
    parser.add_argument("--file-filter", "-f", default=None, help="Filter results to a specific file path")
    parser.add_argument("--stats", action="store_true", help="Show collection stats and exit")
    parser.add_argument("--collection", default=None, help="Collection name (overrides .env)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = Settings()

    # Override collection if specified via CLI
    if args.collection:
        from dataclasses import replace
        settings = replace(settings, feeder=replace(settings.feeder, collection=args.collection))

    print("=" * 60)
    print("  Vector DB Query Tester (no LLM)")
    print("=" * 60)

    db = connect(settings)

    if args.stats:
        collection_stats(db)
    elif args.query:
        query_similar(db, query=args.query, k=args.top_k, file_filter=args.file_filter)
    else:
        interactive_loop(db)


if __name__ == "__main__":
    main()

