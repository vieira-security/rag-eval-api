"""Integração com o modelo real (fastembed). Fora do CI padrão.

Baixa o modelo (~220 MB) na primeira vez. Rode com:

    uv run pytest -m slow
"""

from pathlib import Path

import numpy as np
import pytest

from rag_eval.chunking import chunk_documents
from rag_eval.embeddings import FastEmbedEmbedder
from rag_eval.ingest import load_documents
from rag_eval.retrieval import Retriever, build_index

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    embedder = FastEmbedEmbedder()
    store, _ = build_index(chunk_documents(load_documents(SAMPLE_DIR)), embedder)
    return Retriever(store, embedder)


def test_real_model_returns_384_dim_vectors() -> None:
    vectors = FastEmbedEmbedder().embed(["Olá, mundo", "Posso trocar um livro?"])

    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32


@pytest.mark.parametrize(
    ("question", "expected_document", "key_fact"),
    [
        ("A que horas a loja abre no domingo?", "horario-e-contato.txt", "12h"),
        (
            "Posso devolver uma compra do site e receber reembolso?",
            "politica-de-trocas.md",
            "reembolso",
        ),
    ],
)
def test_real_model_top_result_has_the_key_fact(
    retriever: Retriever, question: str, expected_document: str, key_fact: str
) -> None:
    (top,) = retriever.search(question, k=1)

    assert top.document_id == expected_document
    assert key_fact in top.text


def test_real_model_finds_exchange_deadline_in_top_3(retriever: Retriever) -> None:
    # Limitação conhecida (ver README): o documento certo vem em 1º, mas o chunk
    # com "30 dias corridos" fica em 2º. Por isso conferimos o top 3, não o 1º.
    results = retriever.search("Em quantos dias posso trocar um livro?", k=3)

    assert results[0].document_id == "politica-de-trocas.md"
    assert any(
        r.document_id == "politica-de-trocas.md" and "30 dias corridos" in r.text for r in results
    )
