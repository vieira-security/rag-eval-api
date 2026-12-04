from pathlib import Path

import pytest

from conftest import FakeEmbedder, FakeLLM
from rag_eval.chunking import chunk_documents
from rag_eval.generation import (
    UNKNOWN_ANSWER,
    answer_question,
    build_prompt,
    extract_citations,
    is_unknown_answer,
)
from rag_eval.ingest import load_documents
from rag_eval.retrieval import Retriever, SearchResult, build_index

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

SOURCES = [
    SearchResult("c1", "horario.txt", 0, 30, 0.9, "Aos domingos abrimos das 12h às 18h."),
    SearchResult("c2", "trocas.md", 100, 140, 0.7, "Trocas em até 30 dias corridos."),
    SearchResult("c3", "fidelidade.md", 50, 80, 0.2, "Cada real gasto vale 1 ponto."),
]


@pytest.fixture
def retriever(fake_embedder: FakeEmbedder) -> Retriever:
    store, _ = build_index(chunk_documents(load_documents(SAMPLE_DIR)), fake_embedder)
    return Retriever(store, fake_embedder)


def test_prompt_numbers_every_source_in_order() -> None:
    prompt = build_prompt("A que horas abre no domingo?", SOURCES)

    for n, source in enumerate(SOURCES, start=1):
        assert f"[{n}] (documento: {source.document_id})\n{source.text}" in prompt
    assert prompt.index("[1] (documento") < prompt.index("[2] (documento")
    assert prompt.index("[2] (documento") < prompt.index("[3] (documento")
    assert "[4]" not in prompt
    assert "Pergunta: A que horas abre no domingo?" in prompt


def test_prompt_asks_for_citations_and_unknown_answer() -> None:
    prompt = build_prompt("pergunta", SOURCES)

    assert "APENAS as fontes" in prompt
    assert "[1] ou [2]" in prompt
    assert UNKNOWN_ANSWER in prompt


def test_extract_citations_maps_numbers_to_chunks() -> None:
    answer = "Abre às 12h [1]. Trocas em 30 dias [2][1]. Pontos [3, 2]."

    citations, invalid = extract_citations(answer, SOURCES)

    assert [c.n for c in citations] == [1, 2, 3]
    assert invalid == []
    first = citations[0]
    assert (first.chunk_id, first.document_id, first.start, first.end) == (
        "c1",
        "horario.txt",
        0,
        30,
    )
    assert first.snippet == SOURCES[0].text
    assert first.score == pytest.approx(0.9)


def test_extract_citations_flags_sources_that_do_not_exist() -> None:
    citations, invalid = extract_citations("Algo [2]. Outra coisa [7] e [0]. Mais [7].", SOURCES)

    assert [c.n for c in citations] == [2]
    assert invalid == [7, 0]


def test_extract_citations_ignores_non_numeric_brackets() -> None:
    citations, invalid = extract_citations("Veja [a], [] e [1-3].", SOURCES)

    assert (citations, invalid) == ([], [])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (UNKNOWN_ANSWER, True),
        ("nao sei, os documentos não falam disso", True),
        ('"Não sei com base nos documentos fornecidos."', True),
        ("A loja abre às 12h [1]. Não sei o horário de feriado.", False),
    ],
)
def test_is_unknown_answer(text: str, expected: bool) -> None:
    assert is_unknown_answer(text) is expected


def test_answer_question_uses_retrieved_chunks_and_citations(
    retriever: Retriever, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "Trocas de livros em até 30 dias [1]. Veja também [9]."

    result = answer_question("prazo para trocar livro com nota fiscal", retriever, fake_llm, k=2)

    (prompt,) = fake_llm.prompts
    assert "[1] (documento: politica-de-trocas.md)" in prompt
    assert "[2] (documento:" in prompt and "[3] (documento:" not in prompt
    assert result.answer == fake_llm.reply
    assert [c.n for c in result.citations] == [1]
    assert result.citations[0].document_id == "politica-de-trocas.md"
    assert result.citations[0].snippet in prompt
    assert result.invalid_citations == [9]
    assert result.unknown is False
    assert result.model == "fake-llm"


def test_unknown_answer_has_no_citations(retriever: Retriever) -> None:
    llm = FakeLLM(reply=f"{UNKNOWN_ANSWER} [1]")

    result = answer_question("qual a capital da Mongólia?", retriever, llm)

    assert result.unknown is True
    assert result.citations == []
    assert result.invalid_citations == []


def test_empty_index_answers_unknown_without_calling_llm(
    fake_embedder: FakeEmbedder, fake_llm: FakeLLM
) -> None:
    store, _ = build_index([], fake_embedder)

    result = answer_question("qualquer coisa", Retriever(store, fake_embedder), fake_llm)

    assert result.answer == UNKNOWN_ANSWER
    assert result.unknown is True
    assert fake_llm.prompts == []
