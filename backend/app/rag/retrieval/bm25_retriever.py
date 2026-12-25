"""BM25 keyword retrieval for historical IT incident documents."""

import logging
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


class BM25IncidentRetriever:
    """Retrieve incident documents ranked by BM25 keyword relevance."""

    def __init__(self, documents: list[Document]) -> None:
        """Validate incident documents and build a deterministic BM25 index."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list of LangChain Document objects")
        if not documents:
            raise ValueError("documents must contain at least one Document")

        self._documents = tuple(documents)
        self._tokenized_documents: list[list[str]] = []
        for index, document in enumerate(self._documents):
            if not isinstance(document, Document):
                raise TypeError(
                    f"Document at index {index} must be a LangChain Document"
                )
            if not document.page_content.strip():
                raise ValueError(
                    f"Document at index {index} has empty page_content"
                )
            self._tokenized_documents.append(self._tokenize(document.page_content))

        if not any(self._tokenized_documents):
            raise ValueError("documents must contain searchable text")

        self._document_token_sets = [
            set(tokens) for tokens in self._tokenized_documents
        ]
        self._corpus_tokens = set().union(*self._document_token_sets)
        try:
            self._bm25 = BM25Okapi(self._tokenized_documents)
        except Exception as exc:
            logger.exception("Failed to build BM25 index")
            raise ValueError(f"Could not build BM25 index: {exc}") from exc

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_PATTERN.findall(text.casefold())

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Return up to ``k`` original documents matching the query terms."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        query_tokens = self._tokenize(query)
        if not query_tokens or not self._corpus_tokens.intersection(query_tokens):
            return []

        try:
            scores = self._bm25.get_scores(query_tokens)
        except Exception as exc:
            logger.exception("BM25 scoring failed")
            raise RuntimeError(f"Could not score BM25 query: {exc}") from exc

        matching_indices = [
            index
            for index, tokens in enumerate(self._document_token_sets)
            if tokens.intersection(query_tokens)
        ]
        ranked_indices = sorted(
            matching_indices,
            key=lambda index: (-float(scores[index]), index),
        )
        return [self._documents[index] for index in ranked_indices[:k]]
