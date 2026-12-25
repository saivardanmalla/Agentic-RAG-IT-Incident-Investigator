from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from backend.app.rag.rag_chain import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    IncidentRAGChain,
    IncidentRAGResponse,
)


def _document(
    incident_id: str = "INC001",
    service: str = "Payment API",
    content: str = "Payment API returned HTTP 500 errors.",
) -> Document:
    return Document(
        page_content=content,
        metadata={
            "incident_id": incident_id,
            "service": service,
            "severity": "high",
            "status": "resolved",
        },
    )


def _chain(
    documents: list[Document] | None = None,
    answer: str = "The payment API failed due to a connection pool issue.",
) -> tuple[MagicMock, MagicMock, IncidentRAGChain]:
    retriever_manager = MagicMock()
    retriever_manager.retrieve.return_value = documents or []
    llm = MagicMock()
    llm.invoke.return_value = answer
    return retriever_manager, llm, IncidentRAGChain(retriever_manager, llm)


def test_initialization_accepts_manager_and_injected_llm() -> None:
    manager = MagicMock()
    llm = MagicMock()

    chain = IncidentRAGChain(manager, llm)

    assert chain.retriever_manager is manager
    assert chain.llm is llm


def test_initialization_rejects_manager_without_retrieve() -> None:
    with pytest.raises(TypeError, match="retriever_manager"):
        IncidentRAGChain(object(), MagicMock())  # type: ignore[arg-type]


def test_initialization_rejects_llm_without_invoke() -> None:
    with pytest.raises(TypeError, match="llm"):
        IncidentRAGChain(MagicMock(), object())


def test_successful_retrieval_and_generation_returns_structured_response() -> None:
    document = _document()
    manager, llm, chain = _chain(
        [document],
        "The payment API returned HTTP 500 errors [INC001].",
    )

    response = chain.invoke("Why did payment fail?", strategy="semantic", k=2)

    assert isinstance(response, IncidentRAGResponse)
    assert response.question == "Why did payment fail?"
    assert response.retrieved_documents == [document]
    assert response.source_incident_ids == ["INC001"]
    assert response.retrieval_strategy == "semantic"
    assert "Sources: INC001 (Payment API)" in response.answer
    manager.retrieve.assert_called_once_with(
        "Why did payment fail?",
        strategy="semantic",
        k=2,
    )
    llm.invoke.assert_called_once()


@pytest.mark.parametrize("strategy", ["semantic", "bm25", "hybrid", "rrf"])
def test_supported_strategies_are_passed_to_retriever_manager(
    strategy: str,
) -> None:
    manager, _, chain = _chain([_document()])

    response = chain.invoke("incident details", strategy=strategy)

    assert response.retrieval_strategy == strategy
    manager.retrieve.assert_called_once_with(
        "incident details",
        strategy=strategy,
        k=5,
    )


def test_context_format_contains_incident_source_and_document_details() -> None:
    context = IncidentRAGChain.format_context(
        [_document(content="Database connections timed out.")]
    )

    assert "[INC001]" in context
    assert '"service":"Payment API"' in context
    assert "Database connections timed out." in context


def test_source_incident_ids_are_extracted_uniquely_in_order() -> None:
    documents = [
        _document("INC001"),
        _document("INC001", content="Another chunk from the same incident."),
        _document("INC002", service="Database"),
        Document(page_content="No incident ID", metadata={"service": "Network"}),
    ]
    _, _, chain = _chain(documents)

    response = chain.invoke("Find related incidents")

    assert response.source_incident_ids == ["INC001", "INC002"]


def test_insufficient_evidence_skips_llm_and_returns_clear_answer() -> None:
    _, llm, chain = _chain([])

    response = chain.invoke("What caused the unknown outage?")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.retrieved_documents == []
    assert response.source_incident_ids == []
    llm.invoke.assert_not_called()


def test_prompt_requires_grounded_answers_and_incident_citations() -> None:
    document = _document()
    _, llm, chain = _chain([document])

    chain.invoke("What happened?")

    prompt = llm.invoke.call_args.args[0]
    assert "Do not infer or invent facts" in prompt
    assert "insufficient evidence" in prompt
    assert "[INC001]" in prompt
    assert document.page_content in prompt


def test_llm_failure_is_wrapped_with_clear_message() -> None:
    _, llm, chain = _chain([_document()])
    llm.invoke.side_effect = OSError("provider unavailable")

    with pytest.raises(
        RuntimeError,
        match="Could not generate an incident answer: provider unavailable",
    ):
        chain.invoke("What happened?")


def test_retriever_failure_is_wrapped_with_clear_message() -> None:
    manager, _, chain = _chain()
    manager.retrieve.side_effect = RuntimeError("index unavailable")

    with pytest.raises(
        RuntimeError,
        match="Could not retrieve incident evidence: index unavailable",
    ):
        chain.invoke("What happened?")


@pytest.mark.parametrize("question", ["", " ", "\t"])
def test_empty_question_is_rejected(question: str) -> None:
    manager, llm, chain = _chain()

    with pytest.raises(ValueError, match="question must not be empty"):
        chain.invoke(question)

    manager.retrieve.assert_not_called()
    llm.invoke.assert_not_called()


def test_invalid_top_k_is_rejected() -> None:
    _, _, chain = _chain()

    with pytest.raises(ValueError, match="k must be greater than zero"):
        chain.invoke("Question?", k=0)


def test_non_integer_top_k_is_rejected() -> None:
    _, _, chain = _chain()

    with pytest.raises(TypeError, match="k must be an integer"):
        chain.invoke("Question?", k=1.5)  # type: ignore[arg-type]


def test_invalid_strategy_is_rejected_before_retrieval() -> None:
    manager, _, chain = _chain()

    with pytest.raises(ValueError, match="Unsupported retrieval strategy"):
        chain.invoke("Question?", strategy="hybrid-rrf")

    manager.retrieve.assert_not_called()


def test_non_text_llm_response_is_reported() -> None:
    _, llm, chain = _chain([_document()])
    llm.invoke.return_value = object()

    with pytest.raises(
        RuntimeError,
        match="Could not generate an incident answer: The LLM response must",
    ):
        chain.invoke("What happened?")


def test_langchain_message_response_is_supported() -> None:
    from langchain_core.messages import AIMessage

    _, llm, chain = _chain([_document()])
    llm.invoke.return_value = AIMessage(
        content="The payment service failed [INC001]."
    )

    response = chain.invoke("What happened?")

    assert response.answer.startswith("The payment service failed [INC001].")
    assert "Sources: INC001 (Payment API)" in response.answer


def test_injected_manager_and_llm_complete_without_external_calls() -> None:
    document = _document(content="Authentication service certificate expired.")
    manager = MagicMock()
    manager.retrieve.return_value = [document]
    llm = MagicMock()
    llm.invoke.return_value = (
        "The authentication service was unavailable because its certificate "
        "expired [INC001]."
    )
    chain = IncidentRAGChain(manager, llm)

    response = chain.invoke(
        "Why was authentication unavailable?",
        strategy="rrf",
        k=3,
    )

    assert response.source_incident_ids == ["INC001"]
    assert "expired [INC001]" in response.answer
    assert llm.invoke.call_count == 1
