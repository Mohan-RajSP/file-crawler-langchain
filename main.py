"""
prompt-chain.py — Entry point and composition root.

This is where concrete providers are wired together via dependency
injection.  Everything above this layer talks only to interfaces.

Usage:
    python prompt-chain.py feed --folder ../app/src
    python prompt-chain.py feed --folder ../app/src --collection my_col
"""

import argparse
import os
import sys

# Ensure the package root is on sys.path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.settings import Settings
from core.text_processor import ProcessorRouter
from providers.embeddings import create_embedding_provider
from providers.llm import create_llm_provider
from providers.vectorstore_chroma import ChromaVectorStore
from agents.feeder import FeederAgent
from agents.query import QueryAgent


def cmd_feed(args: argparse.Namespace, settings: Settings) -> None:
    """Wire up dependencies and run the feeder agent."""

    # --- Resolve effective values (CLI overrides .env) -------------------
    host = args.chroma_host or settings.vectorstore.host
    port = args.chroma_port or settings.vectorstore.port
    collection = args.collection or settings.feeder.collection
    chunk_size = args.chunk_size or settings.feeder.chunk_size
    chunk_overlap = args.chunk_overlap or settings.feeder.chunk_overlap
    batch_size = args.batch_size or settings.feeder.batch_size

    # --- Build embedding provider from settings / CLI overrides ----------
    embed_settings = settings.embedding
    if args.embedding_provider or args.embedding_model:
        from dataclasses import replace
        overrides = {}
        if args.embedding_provider:
            overrides["provider"] = args.embedding_provider
        if args.embedding_model:
            overrides["model_name"] = args.embedding_model
        embed_settings = replace(embed_settings, **overrides)

    print(f"[main] Embedding provider : {embed_settings.provider}")
    print(f"[main] Embedding model    : {embed_settings.model_name}")
    if embed_settings.provider.lower() == "ollama":
        print(f"[main] Ollama base URL    : {settings.ollama.base_url}")
    embedding_provider = create_embedding_provider(embed_settings, ollama_settings=settings.ollama)
    embeddings = embedding_provider.get_embeddings()

    print(f"[main] Connecting to vector store: {settings.vectorstore.base_url}")
    vector_db = ChromaVectorStore(
        host=host,
        port=port,
        collection_name=collection,
        embeddings=embeddings,
    )

    # Verify connectivity
    if not vector_db.heartbeat():
        print(f"[main] ERROR: Cannot reach vector store at {settings.vectorstore.base_url}")
        print(f"[main] Start the server first:  python run_chroma.py")
        raise SystemExit(1)

    stored = vector_db.count()
    print(f"[main] Collection '{collection}' — {stored} chunks already stored")

    processor_router = ProcessorRouter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # --- Create agent and run --------------------------------------------
    feeder_agent = FeederAgent(db=vector_db, processor_router=processor_router, batch_size=batch_size)
    result = feeder_agent.feed(folder=args.folder)

    print(f"[main] Final collection count: {vector_db.count()}")
    return result


def cmd_query(args: argparse.Namespace, settings: Settings) -> None:
    """Wire up dependencies and run the query agent."""

    # --- Resolve effective values (CLI overrides .env) -------------------
    host = args.chroma_host or settings.vectorstore.host
    port = args.chroma_port or settings.vectorstore.port
    collection = args.collection or settings.feeder.collection
    top_k = args.top_k

    # --- Build embedding provider ----------------------------------------
    embed_settings = settings.embedding
    if args.embedding_provider or args.embedding_model:
        from dataclasses import replace
        overrides = {}
        if args.embedding_provider:
            overrides["provider"] = args.embedding_provider
        if args.embedding_model:
            overrides["model_name"] = args.embedding_model
        embed_settings = replace(embed_settings, **overrides)

    embedding_provider = create_embedding_provider(embed_settings, ollama_settings=settings.ollama)
    embeddings = embedding_provider.get_embeddings()

    # --- Build vector store -----------------------------------------------
    vector_db = ChromaVectorStore(
        host=host, port=port,
        collection_name=collection, embeddings=embeddings,
    )

    if not vector_db.heartbeat():
        print(f"[main] ERROR: Cannot reach vector store at {settings.vectorstore.base_url}")
        print(f"[main] Start the server first:  python run_chroma.py")
        raise SystemExit(1)

    print(f"[main] Collection '{collection}' — {vector_db.count()} chunks stored")

    # --- Build LLM -------------------------------------------------------
    llm_settings = settings.llm
    if args.llm_provider or args.llm_model:
        from dataclasses import replace
        overrides = {}
        if args.llm_provider:
            overrides["provider"] = args.llm_provider
        if args.llm_model:
            overrides["model_name"] = args.llm_model
        llm_settings = replace(llm_settings, **overrides)

    print(f"[main] LLM provider : {llm_settings.provider}")
    print(f"[main] LLM model    : {llm_settings.model_name}")
    llm_provider = create_llm_provider(llm_settings, ollama_settings=settings.ollama)
    llm = llm_provider.get_llm()

    # --- Create agent and run --------------------------------------------
    agent = QueryAgent(db=vector_db, llm=llm, top_k=top_k)

    if args.question:
        # Single question mode
        answer = agent.ask(args.question)
        print(f"\n{'─' * 60}")
        print(answer)
        print(f"{'─' * 60}")
    else:
        # Interactive mode
        print(f"\n[main] Interactive mode — type a question or 'quit' to exit.\n")
        while True:
            try:
                question = input("question> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n[main] Bye!")
                break
            if not question or question.lower() in ("quit", "exit", "q"):
                print("[main] Bye!")
                break
            answer = agent.ask(question)
            print(f"\n{'─' * 60}")
            print(answer)
            print(f"{'─' * 60}\n")


def cmd_reset(args: argparse.Namespace, settings: Settings) -> None:
    """Delete all chunks from the collection and start fresh."""

    host = args.chroma_host or settings.vectorstore.host
    port = args.chroma_port or settings.vectorstore.port
    collection = args.collection or settings.feeder.collection

    # Embeddings are needed to rebuild the LangChain Chroma wrapper
    embed_settings = settings.embedding
    embedding_provider = create_embedding_provider(embed_settings, ollama_settings=settings.ollama)
    embeddings = embedding_provider.get_embeddings()

    vector_db = ChromaVectorStore(
        host=host, port=port,
        collection_name=collection, embeddings=embeddings,
    )

    if not vector_db.heartbeat():
        print(f"[main] ERROR: Cannot reach vector store at {settings.vectorstore.base_url}")
        raise SystemExit(1)

    count_before = vector_db.count()
    print(f"[main] Collection '{collection}' has {count_before} chunks.")

    if count_before == 0:
        print("[main] Collection is already empty. Nothing to reset.")
        return

    if not args.yes:
        confirm = input(f"[main] Delete ALL {count_before} chunks from '{collection}'? [y/N] ").strip().lower()
        if confirm not in ("y", "yes"):
            print("[main] Reset cancelled.")
            return

    vector_db.reset_collection()
    print(f"[main] Collection '{collection}' reset. Chunks: {count_before} → {vector_db.count()}")


def cmd_delete_folder(args: argparse.Namespace, settings: Settings) -> None:
    """Delete all chunks that were indexed from a specific folder."""

    host = args.chroma_host or settings.vectorstore.host
    port = args.chroma_port or settings.vectorstore.port
    collection = args.collection or settings.feeder.collection
    folder = os.path.abspath(args.folder)

    embed_settings = settings.embedding
    embedding_provider = create_embedding_provider(embed_settings, ollama_settings=settings.ollama)
    embeddings = embedding_provider.get_embeddings()

    vector_db = ChromaVectorStore(
        host=host, port=port,
        collection_name=collection, embeddings=embeddings,
    )

    if not vector_db.heartbeat():
        print(f"[main] ERROR: Cannot reach vector store at {settings.vectorstore.base_url}")
        raise SystemExit(1)

    # Count chunks from this folder
    results = vector_db.get_by_filter(
        where={"source_folder": folder},
        include=["metadatas"],
    )
    chunk_ids = results.get("ids", [])
    count = len(chunk_ids)

    if count == 0:
        print(f"[main] No chunks found from folder: {folder}")
        # Show available folders to help the user
        all_data = vector_db.get_all(include=["metadatas"])
        folders = sorted({m.get("source_folder", "?") for m in all_data.get("metadatas", []) if m})
        if folders:
            print(f"[main] Available folders in collection '{collection}':")
            for f in folders:
                print(f"         {f}")
        return

    print(f"[main] Found {count} chunks from folder: {folder}")

    if not args.yes:
        confirm = input(f"[main] Delete all {count} chunks from this folder? [y/N] ").strip().lower()
        if confirm not in ("y", "yes"):
            print("[main] Cancelled.")
            return

    vector_db.delete_by_filter(where={"source_folder": folder})
    print(f"[main] Deleted {count} chunks. Collection now has {vector_db.count()} chunks.")


def cmd_list_folders(args: argparse.Namespace, settings: Settings) -> None:
    """List all indexed source folders and their chunk counts."""

    host = args.chroma_host or settings.vectorstore.host
    port = args.chroma_port or settings.vectorstore.port
    collection = args.collection or settings.feeder.collection

    embed_settings = settings.embedding
    embedding_provider = create_embedding_provider(embed_settings, ollama_settings=settings.ollama)
    embeddings = embedding_provider.get_embeddings()

    vector_db = ChromaVectorStore(
        host=host, port=port,
        collection_name=collection, embeddings=embeddings,
    )

    if not vector_db.heartbeat():
        print(f"[main] ERROR: Cannot reach vector store at {settings.vectorstore.base_url}")
        raise SystemExit(1)

    total = vector_db.count()
    print(f"[main] Collection '{collection}' — {total} total chunks\n")

    if total == 0:
        print("[main] Collection is empty.")
        return

    all_data = vector_db.get_all(include=["metadatas"])
    metas = all_data.get("metadatas", [])

    # Group by source_folder
    folder_counts: dict[str, int] = {}
    folder_files: dict[str, set[str]] = {}
    for m in metas:
        if not m:
            continue
        sf = m.get("source_folder", "(unknown)")
        fp = m.get("file_path", "")
        folder_counts[sf] = folder_counts.get(sf, 0) + 1
        if sf not in folder_files:
            folder_files[sf] = set()
        if fp:
            folder_files[sf].add(fp)

    print(f"  {'Folder':<60} {'Files':>6} {'Chunks':>8}")
    print(f"  {'─' * 60} {'─' * 6} {'─' * 8}")
    for sf in sorted(folder_counts):
        files = len(folder_files.get(sf, set()))
        chunks = folder_counts[sf]
        print(f"  {sf:<60} {files:>6} {chunks:>8}")

    print(f"\n  Total: {len(folder_counts)} folder(s), {total} chunks")


# ======================================================================
# CLI
# ======================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SME Agent — AI-powered MFE codebase tooling",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # --- feed sub-command ------------------------------------------------
    feed_p = sub.add_parser("feed", help="Index MFE source files into the vector store")
    feed_p.add_argument("--folder", required=True, help="Path to the MFE folder to index")
    feed_p.add_argument("--embedding-provider", default=None, help="Embedding provider: huggingface, ollama, openai (overrides .env)")
    feed_p.add_argument("--embedding-model", default=None, help="Embedding model name (overrides .env)")
    feed_p.add_argument("--chroma-host", default=None, help="ChromaDB host (overrides .env)")
    feed_p.add_argument("--chroma-port", type=int, default=None, help="ChromaDB port (overrides .env)")
    feed_p.add_argument("--collection", default=None, help="Collection name (overrides .env)")
    feed_p.add_argument("--chunk-size", type=int, default=None, help="Chunk size (overrides .env)")
    feed_p.add_argument("--chunk-overlap", type=int, default=None, help="Chunk overlap (overrides .env)")
    feed_p.add_argument("--batch-size", type=int, default=None, help="Batch size (overrides .env)")

    # --- query sub-command -----------------------------------------------
    query_p = sub.add_parser("query", help="Ask questions about the indexed codebase")
    query_p.add_argument("--question", "-q", default=None, help="Single question (omit for interactive mode)")
    query_p.add_argument("--top-k", "-k", type=int, default=4, help="Number of context chunks to retrieve (default: 4)")
    query_p.add_argument("--llm-provider", default=None, help="LLM provider: ollama, openai (overrides .env)")
    query_p.add_argument("--llm-model", default=None, help="LLM model name (overrides .env)")
    query_p.add_argument("--embedding-provider", default=None, help="Embedding provider (overrides .env)")
    query_p.add_argument("--embedding-model", default=None, help="Embedding model name (overrides .env)")
    query_p.add_argument("--chroma-host", default=None, help="ChromaDB host (overrides .env)")
    query_p.add_argument("--chroma-port", type=int, default=None, help="ChromaDB port (overrides .env)")
    query_p.add_argument("--collection", default=None, help="Collection name (overrides .env)")

    # --- reset sub-command -----------------------------------------------
    reset_p = sub.add_parser("reset", help="Delete all chunks from a collection")
    reset_p.add_argument("--collection", default=None, help="Collection name (overrides .env)")
    reset_p.add_argument("--chroma-host", default=None, help="ChromaDB host (overrides .env)")
    reset_p.add_argument("--chroma-port", type=int, default=None, help="ChromaDB port (overrides .env)")
    reset_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    # --- delete-folder sub-command ---------------------------------------
    del_p = sub.add_parser("delete-folder", help="Delete all chunks indexed from a specific folder")
    del_p.add_argument("--folder", required=True, help="Source folder path (as stored in metadata)")
    del_p.add_argument("--collection", default=None, help="Collection name (overrides .env)")
    del_p.add_argument("--chroma-host", default=None, help="ChromaDB host (overrides .env)")
    del_p.add_argument("--chroma-port", type=int, default=None, help="ChromaDB port (overrides .env)")
    del_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    # --- list-folders sub-command ----------------------------------------
    list_p = sub.add_parser("list-folders", help="List all indexed source folders with file/chunk counts")
    list_p.add_argument("--collection", default=None, help="Collection name (overrides .env)")
    list_p.add_argument("--chroma-host", default=None, help="ChromaDB host (overrides .env)")
    list_p.add_argument("--chroma-port", type=int, default=None, help="ChromaDB port (overrides .env)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    settings = Settings()

    if args.command == "feed":
        cmd_feed(args, settings)
    elif args.command == "query":
        cmd_query(args, settings)
    elif args.command == "reset":
        cmd_reset(args, settings)
    elif args.command == "delete-folder":
        cmd_delete_folder(args, settings)
    elif args.command == "list-folders":
        cmd_list_folders(args, settings)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

