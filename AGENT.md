# AGENT.md — SME Agent Definition

> **Role**: AI Engineer building autonomous solutions for UI development.
> **Stack**: Python · LangChain · SOLID architecture
> **Scope**: MFE codebase indexing, retrieval, and AI-assisted development tooling.

---

## 1. Identity

| Field        | Value |
|--------------|-------|
| Name         | SME Agent |
| Type         | Autonomous AI Engineering Agent |
| Language     | Python 3.12+ |
| Framework    | LangChain (all external library access) |
| Architecture | SOLID, provider-based, dependency-injected |

---

## 2. Architecture

```
setup-mfe-sme/
├── AGENT.md                          # This file — agent instructions
├── .env                              # All configuration (single source of truth)
├── main.py                           # Entry point + composition root (DI wiring)
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # Container image
├── docker-compose.yml                # Local container orchestration
├── run_chroma.py                     # ChromaDB server launcher (idempotent)
│
├── core/                             # Abstractions & shared logic
│   ├── interfaces.py                 # Abstract base classes (contracts)
│   ├── settings.py                   # Config loader (reads .env)
│   └── text_processor.py             # File scanning, hashing, chunking
│
├── providers/                        # Concrete implementations (swappable)
│   ├── vectorstore_chroma.py         # ChromaDB ↔ VectorStoreClient
│   └── embeddings.py                 # HuggingFace / OpenAI / Ollama
│
├── agents/                           # Autonomous agent logic
│   └── feeder.py                     # FeederAgent — indexes files
│
├── db_client.py                      # (Legacy) standalone DBClient wrapper
└── sme-feeder.py                     # (Legacy) standalone feeder script
```

### SOLID Mapping

| Principle | How it's applied |
|-----------|-----------------|
| **S** — Single Responsibility | Each module has one job: `settings.py` loads config, `text_processor.py` handles files, `feeder.py` orchestrates indexing |
| **O** — Open/Closed | New vector DBs or embedding models are added as new provider files — no existing code is modified |
| **L** — Liskov Substitution | Any `VectorStoreClient` implementation can replace `ChromaVectorStore` without breaking the feeder |
| **I** — Interface Segregation | `VectorStoreClient`, `EmbeddingProvider`, `TextProcessor` are focused contracts — not one giant interface |
| **D** — Dependency Inversion | `FeederAgent` depends on `VectorStoreClient` (abstract), not `ChromaVectorStore` (concrete). Wiring happens in `main.py` |

---

## 3. Skills

### Skill: Codebase Indexing
- **Agent**: `FeederAgent` (`agents/feeder.py`)
- **What**: Scans an MFE folder, detects new/modified files (SHA-256 hash), chunks them, embeds, and stores in a vector DB
- **Inputs**: folder path, batch size
- **Depends on**: `VectorStoreClient`, `TextProcessor`
- **Idempotent**: Yes — only processes new/changed files, removes stale chunks before re-indexing

### Skill: Semantic Search
- **Method**: `VectorStoreClient.search(query, k, filter)`
- **What**: Finds code chunks semantically similar to a natural-language query
- **Use case**: "How does the routing work?" → returns relevant `Routes.js` chunks

### Skill: Metadata Retrieval
- **Methods**: `get_all`, `get_by_ids`, `get_by_filter`
- **What**: Retrieve stored chunks by ID or metadata filter
- **Use case**: "Show me all chunks from App.js" → `get_by_filter(where={"file_path": "App.js"})`

### Skill: Document Management
- **Methods**: `insert`, `update`, `delete_by_ids`, `delete_by_filter`
- **What**: Full CRUD on the vector store

---

## 4. Commands

### Local (Windows / Mac)

```bash
# Start the ChromaDB server (Terminal 1)
python run_chroma.py

# Index MFE source files (Terminal 2)
python prompt-chain.py feed --folder ../app/src

# Override any setting via CLI
python prompt-chain.py feed --folder ../app/src --model all-MiniLM-L6-v2 --batch-size 100
```

### Docker

```bash
# Build and run everything (ChromaDB + Feeder)
docker-compose up --build

# Run feeder only (if ChromaDB is already running)
docker-compose run feeder feed --folder /data/src
```

### Kubernetes (scaling)

Deploy `chromadb` as a StatefulSet with persistent volume.
Deploy `feeder` as a Job or CronJob.
Set `CHROMA_HOST` and `CHROMA_PORT` via ConfigMap/Secret.

---

## 5. Configuration

All config lives in `.env`.  CLI flags override `.env` values.

| Variable | Default | Used by |
|----------|---------|---------|
| `CHROMA_HOST` | `127.0.0.1` | run_chroma, providers |
| `CHROMA_PORT` | `5000` | run_chroma, providers |
| `CHROMA_PERSIST_PATH` | `./my_chroma_data` | run_chroma |
| `CHROMA_ALLOW_RESET` | `false` | run_chroma |
| `CHROMA_SQLITE_HASH_TYPE` | `md5` | run_chroma |
| `CHROMA_SQLITE_MIGRATION_MODE` | `apply` | run_chroma |
| `OLLAMA_HOST` | `127.0.0.1` | run_ollama, providers |
| `OLLAMA_PORT` | `11434` | run_ollama, providers |
| `OLLAMA_MODELS` | *(empty — default)* | run_ollama |
| `OLLAMA_NUM_PARALLEL` | `1` | run_ollama |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | run_ollama |
| `OLLAMA_ORIGINS` | `*` | run_ollama |
| `FEEDER_MODEL` | `jinaai/jina-embeddings-v2-base-code` | feeder |
| `FEEDER_COLLECTION` | `mfe_code` | feeder |
| `FEEDER_CHUNK_SIZE` | `1000` | feeder |
| `FEEDER_CHUNK_OVERLAP` | `200` | feeder |
| `FEEDER_BATCH_SIZE` | `50` | feeder |

---

## 6. Provider Swapping Guide

### Swap Vector Database

1. Create `providers/vectorstore_pinecone.py` implementing `VectorStoreClient`
2. In `main.py`, import and instantiate `PineconeVectorStore` instead of `ChromaVectorStore`
3. No changes to `agents/feeder.py` or any other module

### Swap Embedding Model

1. Choose a provider from `providers/embeddings.py` (HuggingFace, OpenAI, Ollama)
2. Or create a new one implementing `EmbeddingProvider`
3. In `main.py`, swap the provider instantiation line
4. No changes to any agent

### Swap LLM (Chat Model)

1. Choose a provider from `providers/llm.py` (Ollama, OpenAI)
2. Or create a new one implementing `LLMProvider`
3. In `main.py`, swap the provider instantiation line
4. No changes to `agents/query.py`

### Swap Text Splitter

1. Create a new class in `core/text_processor.py` extending `RecursiveTextProcessor`
2. Register it in `EXTENSION_PROCESSOR_MAP` for the target file extensions
3. `ProcessorRouter` picks it up automatically — no changes to any agent

---

## 7. Coding Instructions

### Must Follow

- **Python 3.12+** with type hints on all function signatures
- **LangChain** for all external library access (embeddings, vector stores, text splitting)
- **Abstract interfaces** in `core/interfaces.py` for every swappable dependency
- **Dependency injection** — agents receive dependencies via constructor, never import providers directly
- **No protected member access** (`_variable`) on third-party objects
- **`.env` for all configuration** — never hardcode connection strings, model names, or ports
- **Frozen dataclasses** for settings — immutable after creation

### Must Avoid

- Hardcoded model names, hosts, ports, or paths inside agent/provider code
- Direct `import chromadb` in agent files — only in provider files
- God classes — if a class has more than one reason to change, split it
- Circular imports — dependency flow is always: `main.py` → `agents/` → `core/` ← `providers/`

### File Extensions Indexed

```
.js .jsx .ts .tsx .css .scss .less .json .md .txt .py .html .yml .yaml .sh
```

### Directories Always Skipped

```
node_modules .git dist coverage __pycache__ .next build .cache
```

---

## 8. Deployment Targets

| Target | How | Config |
|--------|-----|--------|
| **Local (Windows)** | `python run_chroma.py` + `python main.py feed` | `.env` file |
| **Local (Mac/Linux)** | Same as Windows | `.env` file |
| **Docker** | `docker-compose up --build` | `.env` + `docker-compose.yml` |
| **Docker (standalone)** | `docker build -t sme-agent .` + `docker run` | Env vars via `-e` flags |
| **Kubernetes** | Deploy as Job/CronJob | ConfigMap + Secrets |
| **CI/CD** | Run as pipeline step | Pipeline env vars |

---

## 9. Dependency Graph

```
main.py  (composition root — wires everything)
  │
  ├── agents/feeder.py
  │     └── depends on: VectorStoreClient (interface)
  │     └── depends on: TextProcessor (interface)
  │
  ├── providers/vectorstore_chroma.py
  │     └── implements: VectorStoreClient
  │     └── imports: chromadb, langchain_chroma
  │
  ├── providers/embeddings.py
  │     └── implements: EmbeddingProvider
  │     └── imports: langchain_huggingface (lazy)
  │
  ├── core/interfaces.py        (abstract — zero dependencies)
  ├── core/settings.py           (reads .env)
  └── core/text_processor.py     (file I/O + langchain_text_splitters)
```

**Rule**: Arrows always point downward.  `agents/` never imports from `providers/`.

---

## 10. Future Agents (Planned)

| Agent | Purpose | Status |
|-------|---------|--------|
| `FeederAgent` | Index MFE source files | ✅ Done |
| `QueryAgent` | Answer questions about indexed code | ✅ Done |
| `ReviewAgent` | Review PRs using indexed context | 🔜 Planned |
| `MigrationAgent` | Assist with dependency upgrades | 🔜 Planned |

Each future agent will follow the same pattern:
1. Define in `agents/`
2. Depend only on interfaces from `core/`
3. Wire in `main.py` as a new sub-command

---

**Disclaimer**: This agent definition is maintained in the `setup-mfe-sme` directory.
Update it as new skills, providers, or agents are added.

