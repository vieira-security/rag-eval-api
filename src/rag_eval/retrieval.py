"""Indexação (com cache de embeddings) e recuperação top-k.

A recuperação devolve, para cada trecho, o documento de origem e as posições
`start`/`end` no texto original: é isso que vai virar citação no PR 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rag_eval.chunking import Chunk
from rag_eval.embeddings import Embedder, EmbeddingError
from rag_eval.vector_store import VectorStore

DEFAULT_TOP_K = 3


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Quantos embeddings foram calculados agora e quantos vieram do cache."""

    computed: int
    reused: int


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Um trecho recuperado, com o necessário para citá-lo."""

    chunk_id: str
    document_id: str
    start: int
    end: int
    score: float
    text: str


def build_index(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    previous: VectorStore | None = None,
) -> tuple[VectorStore, IndexStats]:
    """Cria um índice para `chunks`, reaproveitando vetores de `previous`.

    Cache por id de chunk: o id é um hash do documento, da posição e do texto,
    então id igual significa trecho igual e o vetor antigo continua válido. Só
    os chunks novos ou alterados passam pelo embedder. O cache é ignorado se
    `previous` foi gerado com outro modelo. Chunks que sumiram dos documentos
    saem do índice.
    """
    can_reuse = previous is not None and previous.model_name == embedder.model_name
    cached: dict[str, np.ndarray] = {}
    if can_reuse:
        for chunk in chunks:
            vector = previous.vector_for(chunk.id)
            if vector is not None:
                cached[chunk.id] = vector

    missing = [chunk for chunk in chunks if chunk.id not in cached]
    computed: dict[str, np.ndarray] = {}
    if missing:
        new_vectors = np.asarray(embedder.embed([chunk.text for chunk in missing]))
        if new_vectors.shape[0] != len(missing):
            raise ValueError(
                f"o embedder devolveu {new_vectors.shape[0]} vetores para {len(missing)} textos"
            )
        computed = {chunk.id: vector for chunk, vector in zip(missing, new_vectors, strict=True)}

    all_vectors = {**cached, **computed}
    if chunks:
        dims = {vector.shape[0] for vector in all_vectors.values()}
        if len(dims) != 1:
            raise ValueError(f"vetores com dimensões diferentes: {sorted(dims)}")
        matrix = np.stack([all_vectors[chunk.id] for chunk in chunks])
    else:
        matrix = np.zeros((0, 0), dtype=np.float32)

    store = VectorStore(model_name=embedder.model_name, chunks=chunks, vectors=matrix)
    return store, IndexStats(computed=len(missing), reused=len(cached))


class Retriever:
    """Busca semântica sobre um `VectorStore`, usando o mesmo modelo da indexação."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        if store.model_name != embedder.model_name:
            raise ValueError(
                f"o índice foi gerado com '{store.model_name}', "
                f"mas o embedder é '{embedder.model_name}'; reindexe"
            )
        self.store = store
        self.embedder = embedder

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """Os `k` trechos mais similares a `question`, do maior score ao menor.

        Raises:
            ValueError: pergunta vazia ou `k` inválido.
            EmbeddingError: o embedder falhou (ex.: não conseguiu baixar o modelo).
        """
        if not question.strip():
            raise ValueError("a pergunta está vazia")
        if k <= 0:
            raise ValueError("k deve ser maior que zero")
        if len(self.store) == 0:
            return []
        try:
            query_vector = np.asarray(self.embedder.embed([question]))[0]
        except Exception as exc:
            raise EmbeddingError(self.embedder.model_name, str(exc)) from exc
        return [
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                start=chunk.start,
                end=chunk.end,
                score=score,
                text=chunk.text,
            )
            for chunk, score in self.store.search(query_vector, k)
        ]
