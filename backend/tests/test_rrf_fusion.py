import pytest
from langchain_core.documents import Document

from backend.app.rag.retrieval.rrf_fusion import ReciprocalRankFusion


def _document(incident_id: str) -> Document:
    return Document(
        page_content=f"Incident {incident_id}",
        metadata={"incident_id": incident_id, "service": "Test Service"},
    )


def _ids(documents: list[Document]) -> list[str]:
    return [document.metadata["incident_id"] for document in documents]


def test_initialization_uses_default_constant() -> None:
    fusion = ReciprocalRankFusion()

    assert fusion.c == 60


def test_rrf_formula_ranks_documents_by_summed_one_based_ranks() -> None:
    a, b, x, y = (_document(identifier) for identifier in ("A", "B", "X", "Y"))
    fusion = ReciprocalRankFusion(c=1)

    results = fusion.fuse(
        semantic_results=[a, b],
        bm25_results=[x, b, y, a],
        k=4,
    )

    # A: 1/(1+1) + 1/(1+4) = 0.7; B: 1/(1+2) + 1/(1+2) = 2/3.
    assert _ids(results)[:2] == ["A", "B"]


def test_semantic_only_results_keep_their_rank_order() -> None:
    semantic_results = [_document("A"), _document("B"), _document("C")]

    results = ReciprocalRankFusion().fuse(semantic_results, [])

    assert results == semantic_results


def test_bm25_only_results_keep_their_rank_order() -> None:
    bm25_results = [_document("A"), _document("B"), _document("C")]

    results = ReciprocalRankFusion().fuse([], bm25_results)

    assert results == bm25_results


def test_document_present_in_both_lists_accumulates_both_scores() -> None:
    semantic_a, shared, semantic_c = (
        _document("A"),
        _document("SHARED"),
        _document("C"),
    )
    bm25_shared = _document("SHARED")
    bm25_b = _document("B")

    results = ReciprocalRankFusion(c=1).fuse(
        [semantic_a, shared, semantic_c],
        [bm25_shared, bm25_b],
        k=4,
    )

    assert _ids(results)[0] == "SHARED"
    assert _ids(results).count("SHARED") == 1


def test_duplicate_documents_are_removed_by_stable_identity() -> None:
    semantic_document = _document("INC001")
    bm25_duplicate = _document("INC001")

    results = ReciprocalRankFusion().fuse(
        [semantic_document],
        [bm25_duplicate],
    )

    assert results == [semantic_document]
    assert results[0] is semantic_document


def test_document_identity_is_independent_of_metadata_key_order() -> None:
    semantic_document = Document(
        page_content="Network failure",
        metadata={"incident_id": "INC001", "service": "Network"},
    )
    bm25_duplicate = Document(
        page_content="Network failure",
        metadata={"service": "Network", "incident_id": "INC001"},
    )

    results = ReciprocalRankFusion().fuse(
        [semantic_document],
        [bm25_duplicate],
    )

    assert results == [semantic_document]


def test_correct_ranking_for_combined_scores() -> None:
    a, b, c = _document("A"), _document("B"), _document("C")

    results = ReciprocalRankFusion(c=1).fuse(
        [a, b],
        [c, b, a],
        k=3,
    )

    # B scores 1/3 + 1/3, A scores 1/2 + 1/4, and C scores 1/2.
    assert _ids(results) == ["A", "B", "C"]


def test_configurable_constant_changes_fusion_ranking() -> None:
    a, b, x, y = (_document(identifier) for identifier in ("A", "B", "X", "Y"))
    semantic_results = [a, b]
    bm25_results = [x, b, y, a]

    small_constant = ReciprocalRankFusion(c=1).fuse(
        semantic_results,
        bm25_results,
        k=4,
    )
    default_constant = ReciprocalRankFusion().fuse(
        semantic_results,
        bm25_results,
        k=4,
    )

    assert _ids(small_constant).index("A") < _ids(small_constant).index("B")
    assert _ids(default_constant).index("B") < _ids(default_constant).index("A")


def test_fusion_respects_configurable_top_k() -> None:
    semantic_results = [_document("A"), _document("B")]
    bm25_results = [_document("C"), _document("D")]

    results = ReciprocalRankFusion().fuse(
        semantic_results,
        bm25_results,
        k=3,
    )

    assert _ids(results) == ["A", "C", "B"]


def test_metadata_and_content_are_preserved_without_modification() -> None:
    document = Document(
        page_content="Payment API failure",
        metadata={"incident_id": "INC001", "service": "Payment API"},
    )
    original_content = document.page_content
    original_metadata = document.metadata.copy()

    result = ReciprocalRankFusion().fuse([document], [])[0]

    assert result is document
    assert result.page_content == original_content
    assert result.metadata == original_metadata


def test_ties_are_broken_by_first_seen_order_deterministically() -> None:
    semantic_results = [_document("SEMANTIC_FIRST"), _document("BM25_FIRST")]
    bm25_results = [_document("BM25_FIRST"), _document("SEMANTIC_FIRST")]
    fusion = ReciprocalRankFusion()

    first_result = fusion.fuse(semantic_results, bm25_results)
    second_result = fusion.fuse(semantic_results, bm25_results)

    assert _ids(first_result) == ["SEMANTIC_FIRST", "BM25_FIRST"]
    assert _ids(second_result) == _ids(first_result)


@pytest.mark.parametrize(
    ("semantic_results", "bm25_results"),
    [([], []), ([_document("A")], []), ([], [_document("B")])],
)
def test_empty_or_single_source_results_are_supported(
    semantic_results: list[Document],
    bm25_results: list[Document],
) -> None:
    results = ReciprocalRankFusion().fuse(semantic_results, bm25_results)

    assert len(results) == len(semantic_results) + len(bm25_results)


@pytest.mark.parametrize("c", [0, -1])
def test_non_positive_constant_is_rejected(c: int) -> None:
    with pytest.raises(ValueError, match="c must be greater than zero"):
        ReciprocalRankFusion(c=c)


@pytest.mark.parametrize("c", [1.5, True, "60"])
def test_non_integer_constant_is_rejected(c: object) -> None:
    with pytest.raises(TypeError, match="c must be an integer"):
        ReciprocalRankFusion(c=c)  # type: ignore[arg-type]


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_top_k_is_rejected(k: int) -> None:
    with pytest.raises(ValueError, match="k must be greater than zero"):
        ReciprocalRankFusion().fuse([], [], k=k)


@pytest.mark.parametrize("k", [1.5, True, "5"])
def test_non_integer_top_k_is_rejected(k: object) -> None:
    with pytest.raises(TypeError, match="k must be an integer"):
        ReciprocalRankFusion().fuse([], [], k=k)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("semantic_results", "bm25_results", "message"),
    [
        (None, [], "semantic results must be a list"),
        ([], None, "BM25 results must be a list"),
        ([object()], [], "semantic result at rank 1"),
        ([], [object()], "BM25 result at rank 1"),
    ],
)
def test_invalid_ranked_results_are_rejected(
    semantic_results: object,
    bm25_results: object,
    message: str,
) -> None:
    with pytest.raises(TypeError, match=message):
        ReciprocalRankFusion().fuse(
            semantic_results,  # type: ignore[arg-type]
            bm25_results,  # type: ignore[arg-type]
        )
