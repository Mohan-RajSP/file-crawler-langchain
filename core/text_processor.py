"""
File scanning, hashing, and text chunking utilities.

Handles all file-system interaction and text splitting.
"""

import os
import hashlib
from pathlib import Path

from core.interfaces import TextProcessor
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter


# ======================================================================
# Constants
# ======================================================================

CODE_EXTENSIONS = {
    ".js", ".jsx", ".ts", ".tsx",
    ".css", ".scss", ".less",
    ".json",
    ".md", ".txt",
    ".py",
    ".html",
    ".yml", ".yaml",
    ".sh",
}

SKIP_DIRS = {
    "node_modules", ".git", "dist", "coverage", ".venv",
    "__pycache__", ".next", "build", ".cache", ".github",
    "file-crawler",  # venv folder in this project
}


# ======================================================================
# Concrete TextProcessor  (Open/Closed — extend by subclassing)
# ======================================================================

class RecursiveTextProcessor(TextProcessor):
    """
    Splits text using LangChain's RecursiveCharacterTextSplitter.

    Suitable for most source-code and documentation files.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def split(self, text: str) -> list[str]:
        if not text.strip():
            return []
        return self.splitter.split_text(text)
    

class RecursiveJavaScriptProcessor(RecursiveTextProcessor):
    """
    Splits text using LangChain's RecursiveCharacterTextSplitter.

    Suitable for most source-code and documentation files.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.JS,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def __repr__(self):
        return "Processor: RecursiveJavaScriptProcessor"

    def __str__(self):
        return "Processor: RecursiveJavaScriptProcessor"


class RecursivePythonProcessor(RecursiveTextProcessor):
    """
    Splits text using LangChain's RecursiveCharacterTextSplitter.

    Suitable for most source-code and documentation files.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def __repr__(self):
        return "Processor: RecursivePythonProcessor"

    def __str__(self):
        return "Processor: RecursivePythonProcessor"


# ======================================================================
# Processor Router — picks the right processor by file extension
# ======================================================================

# Maps file extensions to (ProcessorClass, Language).
# To add a new language: add one line here + create the processor class above.
EXTENSION_PROCESSOR_MAP: dict[str, type[TextProcessor]] = {
    ".js":   RecursiveJavaScriptProcessor,
    ".jsx":  RecursiveJavaScriptProcessor,
    ".ts":   RecursiveJavaScriptProcessor,
    ".tsx":  RecursiveJavaScriptProcessor,
    ".py":   RecursivePythonProcessor,
}


class ProcessorRouter:
    """
    Selects the best TextProcessor for a given file extension.

    Usage:
        router = ProcessorRouter(chunk_size=1000, chunk_overlap=200)
        processor = router.get(".js")   # → RecursiveJavaScriptProcessor
        processor = router.get(".md")   # → RecursiveTextProcessor (fallback)
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._cache: dict[str, TextProcessor] = {}

    def get(self, ext: str) -> TextProcessor:
        """Return the appropriate TextProcessor for the given file extension."""
        ext = ext.lower()
        if ext not in self._cache:
            cls = EXTENSION_PROCESSOR_MAP.get(ext, RecursiveTextProcessor)
            self._cache[ext] = cls(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        return self._cache[ext]



# ======================================================================
# File-system helpers
# ======================================================================

def get_file_hash(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file's content."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for block in iter(lambda: fh.read(8192), b""):
            sha.update(block)
    return sha.hexdigest()


def collect_files(folder_path: str) -> list[str]:
    """Recursively collect files whose extensions are in CODE_EXTENSIONS."""
    files: list[str] = []
    for root, dirs, filenames in os.walk(folder_path):
        print(f"current folder: {folder_path}, root: {root}, dirs: {dirs}, filenames: {filenames}")
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        print(f"dirs filtered: {dirs}")
        for fname in filenames:
            if Path(fname).suffix.lower() in CODE_EXTENSIONS:
                files.append(os.path.join(root, fname))
    return files


def read_file_text(file_path: str) -> str:
    """Read a file as UTF-8 text, ignoring encoding errors."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()

