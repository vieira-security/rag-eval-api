"""Integração com um Ollama de verdade. Fora do CI padrão.

Precisa do Ollama rodando e do modelo baixado (`ollama pull llama3.2:3b`, ou o
modelo de `OLLAMA_MODEL`). Rode com:

    uv run pytest -m ollama
"""

from pathlib import Path

import pytest

from conftest import FakeEmbedder
from rag_eval.chunking import chunk_documents
from rag_eval.generation import answer_question
from rag_eval.ingest import load_documents
from rag_eval.llm import llm_from_env
from rag_eval.retrieval import Retriever, build_index

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

pytestmark = pytest.mark.ollama


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    # Embedder falso: o foco aqui é o LLM, não a recuperação.
    embedder = FakeEmbedder()
    store, _ = build_index(chunk_documents(load_documents(SAMPLE_DIR)), embedder)
    return Retriever(store, embedder)


def test_real_llm_answers_with_valid_citation(retriever: Retriever) -> None:
    result = answer_question("A que horas a loja abre no domingo?", retriever, llm_from_env())

    assert not result.unknown, result.answer
    assert "12" in result.answer
    assert result.citations, result.answer
    assert result.invalid_citations == []
    assert any(c.document_id == "horario-e-contato.txt" for c in result.citations)


def test_real_llm_says_it_does_not_know(retriever: Retriever) -> None:
    result = answer_question("Qual é a capital da Mongólia?", retriever, llm_from_env())

    assert result.unknown, result.answer
