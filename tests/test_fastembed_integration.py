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
    ("question", "expected_document"),
    [
        ("Em quantos dias posso trocar um livro?", "politica-de-trocas.md"),
        ("Que horas a loja abre no domingo?", "horario-e-contato.txt"),
        ("Como funciona o programa de pontos?", "programa-de-fidelidade.md"),
    ],
)
def test_real_model_finds_the_right_document(
    retriever: Retriever, question: str, expected_document: str
) -> None:
    (top,) = retriever.search(question, k=1)

    assert top.document_id == expected_document
