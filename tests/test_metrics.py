import pytest

from rag_eval.generation import UNKNOWN_ANSWER, Answer, extract_citations
from rag_eval.metrics import (
    answer_contains_fact,
    citation_supports_answer,
    contains_fact,
    first_relevant_rank,
    mean_reciprocal_rank,
    rate,
    recall_at_k,
)
from rag_eval.retrieval import SearchResult

# Caso real do PR 4: o fato está em [0:625], mas o modelo citou [931:1451].
FACT_CHUNK = SearchResult(
    "c-fato", "politica-de-trocas.md", 0, 625, 0.8, "Trocar em até 30 dias corridos."
)
OTHER_CHUNK = SearchResult(
    "c-outro", "politica-de-trocas.md", 931, 1451, 0.9, "Não aceitamos troca de revistas."
)
WRONG_DOC = SearchResult("c-doc", "outro.md", 0, 50, 0.95, "Também 30 dias corridos aqui.")


def make_answer(text: str, sources: list[SearchResult], unknown: bool = False) -> Answer:
    citations, invalid = ([], []) if unknown else extract_citations(text, sources)
    return Answer(text, citations, invalid, unknown=unknown, model="fake")


def test_contains_fact_ignores_case_accents_and_spaces() -> None:
    assert contains_fact("Reembolso em até 10 DIAS   UTEIS.", "10 dias úteis")
    assert contains_fact("das 12h às 18h", "12h")
    assert not contains_fact("12 horas", "12h")


def test_first_relevant_rank_needs_expected_document_and_key_fact() -> None:
    results = [WRONG_DOC, OTHER_CHUNK, FACT_CHUNK]

    # WRONG_DOC tem o fato, mas é de outro documento; OTHER_CHUNK é do documento
    # certo, mas não tem o fato.
    assert first_relevant_rank(results, "politica-de-trocas.md", "30 dias corridos") == 3
    assert first_relevant_rank(results, "politica-de-trocas.md", "90 dias") is None
    assert first_relevant_rank([], "politica-de-trocas.md", "30 dias corridos") is None


def test_recall_at_k_with_known_ranks() -> None:
    ranks = [1, 2, 3, None]

    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.75
    assert recall_at_k(ranks, 10) == 0.75
    assert recall_at_k([], 3) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(ranks, 0)


def test_mrr_with_known_ranks() -> None:
    assert mean_reciprocal_rank([1, 2, 4, None]) == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)
    assert mean_reciprocal_rank([1, 1]) == 1.0
    assert mean_reciprocal_rank([None]) == 0.0
    assert mean_reciprocal_rank([]) == 0.0


def test_citation_that_contains_the_fact_supports_the_answer() -> None:
    answer = make_answer("Em até 30 dias corridos [2].", [OTHER_CHUNK, FACT_CHUNK])

    assert answer_contains_fact(answer, "30 dias corridos")
    assert citation_supports_answer(answer, "30 dias corridos")


def test_valid_citation_without_the_fact_does_not_support_the_answer() -> None:
    """O caso do PR 4: resposta certa, citação existente, mas trecho errado."""
    answer = make_answer("Em até 30 dias corridos [1].", [OTHER_CHUNK, FACT_CHUNK])

    assert answer.invalid_citations == []
    assert answer_contains_fact(answer, "30 dias corridos")
    assert not citation_supports_answer(answer, "30 dias corridos")


def test_answer_without_citation_or_with_invalid_citation_is_not_supported() -> None:
    no_citation = make_answer("Em até 30 dias corridos.", [FACT_CHUNK])
    invalid = make_answer("Em até 30 dias corridos [7].", [FACT_CHUNK])

    assert not citation_supports_answer(no_citation, "30 dias corridos")
    assert invalid.invalid_citations == [7]
    assert not citation_supports_answer(invalid, "30 dias corridos")


def test_unknown_answer_never_contains_the_fact() -> None:
    answer = make_answer(UNKNOWN_ANSWER, [FACT_CHUNK], unknown=True)

    assert not answer_contains_fact(answer, "30 dias corridos")
    assert not citation_supports_answer(answer, "30 dias corridos")


def test_rate() -> None:
    assert rate([True, False, True, True]) == 0.75
    assert rate([]) == 0.0
