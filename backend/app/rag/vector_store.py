"""Persistent ChromaDB storage for incident document chunks."""

import hashlib
import json
import logging
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.embeddings import IncidentEmbeddingModel

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "it_incidents"
DEFAULT_PERSIST_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "data" / "chroma_db"
)


class IncidentVectorStore:
    """Store and search incident chunks in a persistent Chroma collection."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        *,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        embedding_function: Embeddings | None = None,
    ) -> None:
        """Initialize a persistent collection and its embedding function.

        ``persist_directory`` and ``embedding_function`` can be overridden for
        isolated tests or alternative application environments.
        """
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)
        self.embedding_function = (
            embedding_function
            if embedding_function is not None
            else IncidentEmbeddingModel()
        )

        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory)
            )
            self._vector_store: Chroma | None = self._create_vector_store()
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize ChromaDB collection "
                f"{self.collection_name!r} at {self.persist_directory}: {exc}"
            ) from exc

    def _create_vector_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            client=self._client,
            embedding_function=self.embedding_function,
        )

    def _get_vector_store(self) -> Chroma:
        if self._vector_store is None:
            try:
                self._vector_store = self._create_vector_store()
            except Exception as exc:
                raise RuntimeError(
                    f"Could not open ChromaDB collection "
                    f"{self.collection_name!r}: {exc}"
                ) from exc
        return self._vector_store

    @staticmethod
    def _document_id(document: Document) -> str:
        try:
            identity = json.dumps(
                {
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Document metadata must be JSON-serializable: {exc}"
            ) from exc
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_metadata(metadata: dict[str, object], index: int) -> None:
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(
                value, (str, int, float, bool)
            ):
                raise ValueError(
                    f"Document at index {index} has unsupported metadata "
                    f"{key!r}; Chroma metadata values must be strings, "
                    "integers, floats, or booleans."
                )

    def add_documents(self, documents: list[Document]) -> None:
        """Embed and upsert document chunks, avoiding duplicate records."""
        if not isinstance(documents, list):
            raise TypeError("documents must be a list of LangChain Document objects")
        if not documents:
            return

        ids: list[str] = []
        for index, document in enumerate(documents):
            if not isinstance(document, Document):
                raise TypeError(
                    f"Document at index {index} must be a LangChain Document"
                )
            if not document.page_content.strip():
                raise ValueError(
                    f"Document at index {index} has empty page_content"
                )
            self._validate_metadata(document.metadata, index)
            ids.append(self._document_id(document))

        try:
            self._get_vector_store().add_documents(documents=documents, ids=ids)
        except Exception as exc:
            logger.exception("Failed to add documents to ChromaDB")
            raise RuntimeError(
                f"Could not add documents to ChromaDB collection "
                f"{self.collection_name!r}: {exc}"
            ) from exc

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        """Return the ``k`` most similar stored chunks for a query."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        try:
            return self._get_vector_store().similarity_search(query, k=k)
        except Exception as exc:
            logger.exception("ChromaDB similarity search failed")
            raise RuntimeError(
                f"Could not search ChromaDB collection "
                f"{self.collection_name!r}: {exc}"
            ) from exc

    def delete_collection(self) -> None:
        """Delete this collection while keeping the persistent client usable."""
        try:
            self._client.delete_collection(self.collection_name)
            self._vector_store = None
        except Exception as exc:
            logger.exception("Failed to delete ChromaDB collection")
            raise RuntimeError(
                f"Could not delete ChromaDB collection "
                f"{self.collection_name!r}: {exc}"
            ) from exc