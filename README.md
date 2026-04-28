# SME Agent — MFE Codebase Indexing & Querying

AI-powered tool that indexes micro-frontend (MFE) source code into a vector database and answers questions about it using a local LLM.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start ChromaDB (Terminal 1)
python run_chroma.py

# 3. Start Ollama on custom port (Terminal 2)
python run_ollama.py

# 4. Index your codebase
python prompt-chain.py feed --folder ../path/to/your/mfe/src

# 5. Ask questions
python prompt-chain.py query -q "How does the routing work?"
```

## Commands

### `feed` — Index source files

Scans a folder, detects new/modified files, chunks them using language-aware splitters, and stores embeddings in the vector store.

```bash
python prompt-chain.py feed --folder <path>
```

| Flag | Default | Description |
|---|---|---|
| `--folder` | *(required)* | Path to the source folder to index |
| `--embedding-provider` | `.env` | Embedding provider: `huggingface`, `ollama`, `openai` |
| `--embedding-model` | `.env` | Embedding model name |
| `--chroma-host` | `.env` | ChromaDB host |
| `--chroma-port` | `.env` | ChromaDB port |
| `--collection` | `.env` | Collection name |
| `--chunk-size` | `.env` | Text chunk size in characters |
| `--chunk-overlap` | `.env` | Overlap between chunks |
| `--batch-size` | `.env` | Insert batch size |

**Examples:**

```bash
# Index with defaults from .env
python prompt-chain.py feed --folder ../mfe-admin/src

# Override embedding model
python prompt-chain.py feed --folder ../mfe-admin/src --embedding-model all-MiniLM-L6-v2

# Override chunk settings
python prompt-chain.py feed --folder ../mfe-admin/src --chunk-size 500 --chunk-overlap 100
```

---

### `query` — Ask questions about the codebase

Retrieves relevant code chunks via semantic search and passes them to an LLM for answering.

```bash
python prompt-chain.py query [--question "your question"]
```

| Flag | Default | Description |
|---|---|---|
| `--question`, `-q` | *(interactive)* | Single question (omit for interactive mode) |
| `--top-k`, `-k` | `4` | Number of context chunks to retrieve |
| `--llm-provider` | `.env` | LLM provider: `ollama`, `openai` |
| `--llm-model` | `.env` | LLM model name |
| `--embedding-provider` | `.env` | Embedding provider |
| `--embedding-model` | `.env` | Embedding model name |
| `--chroma-host` | `.env` | ChromaDB host |
| `--chroma-port` | `.env` | ChromaDB port |
| `--collection` | `.env` | Collection name |

**Examples:**

```bash
# Single question
python prompt-chain.py query -q "How does the navbar component render?"

# Interactive mode
python prompt-chain.py query

# Use a different LLM model
python prompt-chain.py query -q "Explain the auth flow" --llm-model mistral --top-k 8
```

---

### `reset` — Delete all chunks from a collection

Drops and recreates the collection. **Destructive — all data is lost.**

```bash
python prompt-chain.py reset
```

| Flag | Default | Description |
|---|---|---|
| `--collection` | `.env` | Collection name |
| `--chroma-host` | `.env` | ChromaDB host |
| `--chroma-port` | `.env` | ChromaDB port |
| `--yes`, `-y` | `false` | Skip confirmation prompt |

**Examples:**

```bash
# With confirmation prompt
python prompt-chain.py reset

# Skip confirmation
python prompt-chain.py reset --yes
```

---

### `delete-folder` — Delete chunks from a specific source folder

Removes all chunks whose `source_folder` metadata matches the given path. If the folder is not found, lists available folders.

```bash
python prompt-chain.py delete-folder --folder <path>
```

| Flag | Default | Description |
|---|---|---|
| `--folder` | *(required)* | Source folder path (must match stored metadata) |
| `--collection` | `.env` | Collection name |
| `--chroma-host` | `.env` | ChromaDB host |
| `--chroma-port` | `.env` | ChromaDB port |
| `--yes`, `-y` | `false` | Skip confirmation prompt |

**Examples:**

```bash
# Delete chunks from a specific folder
python prompt-chain.py delete-folder --folder C:\projects\mfe-admin\src --yes

# If unsure of the exact path, pass any value — it will list available folders
python prompt-chain.py delete-folder --folder dummy
```

---

### `list-folders` — List all indexed source folders

Shows all folders stored in the collection with file and chunk counts.

```bash
python prompt-chain.py list-folders
```

| Flag | Default | Description |
|---|---|---|
| `--collection` | `.env` | Collection name |
| `--chroma-host` | `.env` | ChromaDB host |
| `--chroma-port` | `.env` | ChromaDB port |

**Example output:**

```
[main] Collection 'mfe_code' — 1234 total chunks

  Folder                                                       Files  Chunks
  ──────────────────────────────────────────────────────────── ────── ────────
  C:\projects\mfe-admin\src                                        18      245
  C:\projects\mfe-auth\src                                         12      189

  Total: 2 folder(s), 1234 chunks
```

---

## Infrastructure Commands

### Start ChromaDB

```bash
python run_chroma.py
```

Idempotent launcher — kills any existing process on the configured port, then starts a fresh ChromaDB server using settings from `.env`.

### Start Ollama

```bash
python run_ollama.py
```

Idempotent launcher — starts the Ollama server on the port configured in `.env` (default: `5001`).

---

## Configuration

All settings live in `.env`. CLI flags override `.env` values.

| Variable | Default | Used by |
|---|---|---|
| `CHROMA_HOST` | `127.0.0.1` | run_chroma, vectorstore |
| `CHROMA_PORT` | `5000` | run_chroma, vectorstore |
| `CHROMA_PERSIST_PATH` | `./my_chroma_data` | run_chroma |
| `CHROMA_ALLOW_RESET` | `false` | run_chroma |
| `OLLAMA_HOST` | `127.0.0.1` | run_ollama, providers |
| `OLLAMA_PORT` | `5001` | run_ollama, providers |
| `OLLAMA_MODELS` | *(empty)* | run_ollama |
| `OLLAMA_NUM_PARALLEL` | `1` | run_ollama |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | run_ollama |
| `OLLAMA_ORIGINS` | `*` | run_ollama |
| `EMBEDDING_PROVIDER` | `ollama` | feed, query |
| `EMBEDDING_MODEL` | `nomic-embed-text:latest` | feed, query |
| `LLM_PROVIDER` | `ollama` | query |
| `LLM_MODEL` | `qwen2.5-coder:7b` | query |
| `FEEDER_COLLECTION` | `mfe_code` | all commands |
| `FEEDER_CHUNK_SIZE` | `1000` | feed |
| `FEEDER_CHUNK_OVERLAP` | `200` | feed |
| `FEEDER_BATCH_SIZE` | `50` | feed |

---

## Architecture

```
main.py                    ← Composition root (DI wiring + CLI)
  ├── agents/
  │     ├── feeder.py      ← FeederAgent (index files)
  │     └── query.py       ← QueryAgent (answer questions)
  ├── providers/
  │     ├── vectorstore_chroma.py  ← ChromaDB implementation
  │     ├── embeddings.py          ← HuggingFace / Ollama / OpenAI
  │     └── llm.py                 ← Ollama / OpenAI chat models
  ├── core/
  │     ├── interfaces.py          ← Abstract contracts (SOLID)
  │     ├── settings.py            ← Frozen dataclass config loader
  │     └── text_processor.py      ← Language-aware chunking + file I/O
  ├── run_chroma.py                ← ChromaDB server launcher
  └── run_ollama.py                ← Ollama server launcher
```

