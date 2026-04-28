"""
Feeder Agent — Indexes MFE repository files into a vector store.

This agent depends ONLY on abstract interfaces (VectorStoreClient,
TextProcessor).  It knows nothing about ChromaDB, HuggingFace, or
any other concrete technology.
"""

import os
from pathlib import Path

from core.interfaces import VectorStoreClient
from core.text_processor import ProcessorRouter, collect_files, get_file_hash, read_file_text


class FeederAgent:
    """
    Scans a folder, detects new/modified files, chunks them,
    and stores the chunks in any vector store.

    Uses a ProcessorRouter to pick the best splitter for each
    file extension (e.g. JS-aware for .jsx, Python-aware for .py,
    generic for .md).
    """

    def __init__(
        self,
        db: VectorStoreClient,
        processor_router: ProcessorRouter,
        batch_size: int = 50,
    ) -> None:
        self.db = db
        self.processor_router = processor_router
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def feed(self, folder: str) -> dict:
        """
        Index all files in *folder*.

        Returns a summary dict with counts of added, updated, skipped,
        and total chunks.
        """
        folder = os.path.abspath(folder)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Folder not found: {folder}")

        print(f"[feeder] Scanning: {folder}")
        all_files = collect_files(folder)
        print(f"[feeder] Found {len(all_files)} indexable files")

        # --- Classify files as new / modified / unchanged ----------------
        persisted_map = self._get_persisted_file_map()
        from pprint import pprint
        print(f"persisted_map------------------>")
        pprint(persisted_map)

        files_to_add = []
        files_to_update = []

        for abs_path in all_files:
            rel_path = os.path.relpath(abs_path, folder)
            file_hash = get_file_hash(abs_path)

            if rel_path not in persisted_map:
                files_to_add.append((abs_path, rel_path, file_hash))
            elif persisted_map[rel_path] != file_hash:
                files_to_update.append((abs_path, rel_path, file_hash))

        skipped = len(all_files) - len(files_to_add) - len(files_to_update)
        print(f"[feeder] New files      : {files_to_add}")
        print(f"[feeder] New files      : {len(files_to_add)}")
        print(f"[feeder] Modified files : {files_to_update}")
        print(f"[feeder] Modified files : {len(files_to_update)}")
        print(f"[feeder] Unchanged     : {skipped} (skipped)")

        files_to_process = files_to_add + files_to_update

        if not files_to_process:
            print("[feeder] Nothing new to index. Done.")
            return {"added": 0, "updated": 0, "skipped": skipped, "chunks": 0}

        # --- Delete stale chunks for modified files ----------------------
        for _, rel_path, _ in files_to_update:
            self.db.delete_by_filter(where={"file_path": rel_path})

        # --- Chunk all files ---------------------------------------------
        all_chunks, all_metadatas, all_ids = self._chunk_files(files_to_process, folder)
        print(f"[feeder] Total chunks to embed and store: {len(all_chunks)}")

        # --- Insert in batches -------------------------------------------
        self._insert_batched(all_chunks, all_metadatas, all_ids)

        total_chunks = len(all_chunks)
        print(f"[feeder] Done — indexed {total_chunks} chunks from {len(files_to_process)} files.")

        return {
            "added": len(files_to_add),
            "updated": len(files_to_update),
            "skipped": skipped,
            "chunks": total_chunks,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_persisted_file_map(self) -> dict[str, str]:
        """Return {relative_file_path: file_hash} for stored documents."""
        try:
            results = self.db.get_all(include=["metadatas"])
            file_map: dict[str, str] = {}
            for meta in results["metadatas"]:
                fp = meta.get("file_path")
                fh = meta.get("file_hash")
                if fp and fh:
                    file_map[fp] = fh
            return file_map
        except Exception:
            return {}

    def _chunk_files(
        self,
        files: list[tuple[str, str, str]],
        folder: str,
    ) -> tuple[list[str], list[dict], list[str]]:
        """Read each file, split into chunks, and build parallel lists."""
        all_chunks: list[str] = []
        all_metadatas: list[dict] = []
        all_ids: list[str] = []

        for abs_path, rel_path, file_hash in files:
            content = read_file_text(abs_path)
            ext = Path(abs_path).suffix
            processor = self.processor_router.get(ext)
            print(f"Extension: {ext}")
            print(f"Processor: {processor}")
            chunks = processor.split(content)

            for idx, chunk_text in enumerate(chunks):
                all_chunks.append(chunk_text)
                all_metadatas.append({
                    "file_path": rel_path,
                    "file_hash": file_hash,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "source_folder": folder,
                })
                all_ids.append(f"{file_hash}_{idx}")

        return all_chunks, all_metadatas, all_ids

    def _insert_batched(
        self,
        texts: list[str],
        metadatas: list[dict],
        ids: list[str],
    ) -> None:
        """Insert texts into the vector store in batches."""
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        for batch_num, start in enumerate(range(0, len(texts), self.batch_size), 1):
            end = min(start + self.batch_size, len(texts))
            print(f"[feeder] Processing batch {batch_num}/{total_batches} ({end - start} chunks) …")
            self.db.insert(
                texts=texts[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end],
            )

