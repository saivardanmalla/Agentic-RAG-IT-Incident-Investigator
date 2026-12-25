"""Semantic retrieval of historical IT incident documents."""

import logging

from langchain_core.documents import Document

from backend.app.rag.vector_store import IncidentVectorStore

logger = logging.getLogger(__name__)


class SemanticIncidentRetriever:
    """Retrieve relevant incident documents through an IncidentVectorStore."""

    def __init__(self, vector_store: IncidentVectorStore) -> None:
        """Initialize the retriever with an existing vector store."""
        if not callable(getattr(vector_store, "similarity_search", None)):
            raise TypeError("vector_store must provide a similarity_search method")
        self.vector_store = vector_store

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Return up to ``k`` incidents relevant to a natural-language query."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        try:
            documents = self.vector_store.similarity_search(query, k=k)
        except Exception as exc:
            logger.exception("Semantic incident retrieval failed")
            raise RuntimeError(f"Semantic incident retrieval failed: {exc}") from exc

        if not documents:
            return []
        if any(not isinstance(document, Document) for document in documents):
            raise RuntimeError(
                "Vector store returned a non-Document result during retrieval."
            )
        return documents
