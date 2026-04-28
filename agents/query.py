"""
Query Agent — Answers questions about the indexed codebase.

This agent depends ONLY on abstract interfaces (VectorStoreClient)
and LangChain base types (BaseChatModel, messages).  It knows nothing
about ChromaDB, Ollama, or any other concrete technology.

Flow:
    question → vector search → build prompt with context → LLM → answer
"""

from core.interfaces import VectorStoreClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage


# ======================================================================
# Default system prompt — assumes the role of a codebase expert
# ======================================================================

SYSTEM_PROMPT = """You are a codebase expert assistant.
Your knowledge comes from indexed source files that were crawled from a micro-frontend (MFE) application.

Rules:
- Answer questions using ONLY the provided context below.
- If the context does not contain enough information, say so honestly.
- Reference file paths when citing code.
- Keep answers concise and developer-friendly.
"""


class QueryAgent:
    """
    Searches the vector store for relevant code chunks,
    builds a prompt with context, and asks the LLM to answer.
    """

    def __init__(
        self,
        db: VectorStoreClient,
        llm: BaseChatModel,
        system_prompt: str = SYSTEM_PROMPT,
        top_k: int = 4,
    ) -> None:
        self.db = db
        self.llm = llm
        self.system_prompt = system_prompt
        self.top_k = top_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """
        Answer a question using context retrieved from the vector store.

        Returns the LLM's response as a plain string.
        """
        # Step 1: Retrieve relevant chunks
        print(f"[query] Searching for top {self.top_k} relevant chunks …")
        results = self.db.search_with_scores(query=question, k=self.top_k)

        print(f"result -----------------> {results}")

        if not results:
            return "No relevant context found in the indexed codebase."

        # Step 2: Build context string from retrieved chunks
        context = self._format_context(results)
        print(f"context -----------------> {context}")
        print(f"[query] Retrieved {len(results)} chunks as context.")

        # Step 3: Build messages and invoke LLM
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=self._build_user_message(question, context)),
        ]

        print(f"[query] Asking LLM …")
        response = self.llm.invoke(messages)

        return response.content

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _format_context(self, results: list[tuple]) -> str:
        """Format search results into a context string for the prompt."""
        parts: list[str] = []
        for doc, score in results:
            meta = doc.metadata if hasattr(doc, "metadata") else {}
            source = meta.get("file_path", "unknown")
            parts.append(f"# Source: {source} (score: {score:.4f})\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _build_user_message(self, question: str, context: str) -> str:
        """Combine the context and question into a single user message."""
        return (
            f"Context from indexed codebase:\n"
            f"```\n{context}\n```\n\n"
            f"Question: {question}"
        )

