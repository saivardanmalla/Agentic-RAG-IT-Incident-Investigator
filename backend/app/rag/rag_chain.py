"""Grounded question answering over retrieved historical IT incidents."""

import json
import logging
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel

from backend.app.rag.retrieval.retriever_manager import (
    SUPPORTED_STRATEGIES,
    IncidentRetrieverManager,
)

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_ANSWER = (
    "Insufficient evidence was retrieved to answer this question."
)


class IncidentRAGResponse(BaseModel):
    """Structured answer with retrieved evidence and source identifiers."""

    question: str
    answer: str
    retrieved_documents: list[Document]
    source_incident_ids: list[str]
    retrieval_strategy: str


class IncidentRAGChain:
    """Retrieve supporting incidents and use an injected LangChain LLM to answer."""

    def __init__(
        self,
        retriever_manager: IncidentRetrieverManager,
        llm: Any,
    ) -> None:
        """Initialize with an existing retriever manager and invokable LLM."""
        if not callable(getattr(retriever_manager, "retrieve", None)):
            raise TypeError("retriever_manager must provide a retrieve method")
        if not callable(getattr(llm, "invoke", None)):
            raise TypeError("llm must provide an invoke method")
        self.retriever_manager = retriever_manager
        self.llm = llm

    @staticmethod
    def format_context(documents: list[Document]) -> str:
        """Format documents with explicit source markers and full metadata."""
        sections: list[str] = []
        for index, document in enumerate(documents, start=1):
            incident_id = document.metadata.get("incident_id")
            source_label = (
                str(incident_id).strip()
                if incident_id is not None and str(incident_id).strip()
                else f"Source {index}"
            )
            try:
                metadata = json.dumps(
                    document.metadata,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Document source {source_label!r} has metadata that cannot "
                    f"be formatted: {exc}"
                ) from exc
            sections.append(
                f"[{source_label}]\n"
                f"Metadata: {metadata}\n"
                f"Incident details:\n{document.page_content}"
            )
        return "\n\n".join(sections)

    @staticmethod
    def _source_incident_ids(documents: list[Document]) -> list[str]:
        incident_ids: list[str] = []
        seen: set[str] = set()
        for document in documents:
            value = document.metadata.get("incident_id")
            if value is None:
                continue
            incident_id = str(value).strip()
            if incident_id and incident_id not in seen:
                seen.add(incident_id)
                incident_ids.append(incident_id)
        return incident_ids

    @staticmethod
    def _source_citations(documents: list[Document]) -> str:
        citations: list[str] = []
        seen: set[str] = set()
        for index, document in enumerate(documents, start=1):
            incident_id_value = document.metadata.get("incident_id")
            incident_id = (
                str(incident_id_value).strip()
                if incident_id_value is not None
                else ""
            )
            label = incident_id or f"Source {index}"
            if label in seen:
                continue
            seen.add(label)
            service_value = document.metadata.get("service")
            service = str(service_value).strip() if service_value is not None else ""
            citations.append(f"{label} ({service})" if service else label)
        return ", ".join(citations)

    @staticmethod
    def _response_text(response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, str):
            answer = content.strip()
            if answer:
                return answer
            raise RuntimeError("The LLM returned an empty answer.")
        if isinstance(content, list):
            text_parts = [
                block["text"]
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            answer = "".join(text_parts).strip()
            if answer:
                return answer
        raise TypeError("The LLM response must contain non-empty text content.")

    def invoke(
        self,
        question: str,
        strategy: str = "hybrid",
        k: int = 5,
    ) -> IncidentRAGResponse:
        """Retrieve evidence and generate a cited answer for ``question``."""
        if not isinstance(question, str):
            raise TypeError("question must be a string")
        if not question.strip():
            raise ValueError("question must not be empty")
        if not isinstance(strategy, str):
            raise TypeError("strategy must be a string")
        normalized_strategy = strategy.casefold()
        if normalized_strategy not in SUPPORTED_STRATEGIES:
            supported = ", ".join(sorted(SUPPORTED_STRATEGIES))
            raise ValueError(
                f"Unsupported retrieval strategy {strategy!r}; "
                f"choose one of: {supported}."
            )
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        try:
            documents = self.retriever_manager.retrieve(
                question,
                strategy=normalized_strategy,
                k=k,
            )
        except Exception as exc:
            logger.exception("Incident retrieval failed in RAG chain")
            raise RuntimeError(f"Could not retrieve incident evidence: {exc}") from exc

        if not isinstance(documents, list) or any(
            not isinstance(document, Document) for document in documents
        ):
            raise RuntimeError(
                "Retriever manager must return a list of LangChain Documents."
            )

        incident_ids = self._source_incident_ids(documents)
        if not documents:
            return IncidentRAGResponse(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                retrieved_documents=[],
                source_incident_ids=[],
                retrieval_strategy=normalized_strategy,
            )

        context = self.format_context(documents)
        prompt = (
            "You are an IT incident investigator. Answer the question using only "
            "the historical incident evidence below. Do not infer or invent facts. "
            "Cite each supported claim using its incident ID in square brackets "
            "(for example, [INC001]). If the evidence does not support an answer, "
            "clearly say that there is insufficient evidence and do not guess.\n\n"
            f"Historical incident evidence:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Evidence-based answer:"
        )
        try:
            answer = self._response_text(self.llm.invoke(prompt))
        except Exception as exc:
            logger.exception("LLM generation failed in RAG chain")
            raise RuntimeError(f"Could not generate an incident answer: {exc}") from exc

        citations = self._source_citations(documents)
        if citations:
            answer = f"{answer}\n\nSources: {citations}"

        return IncidentRAGResponse(
            question=question,
            answer=answer,
            retrieved_documents=documents,
            source_incident_ids=incident_ids,
            retrieval_strategy=normalized_strategy,
        )
