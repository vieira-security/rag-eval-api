"""Vector store em memória com numpy, salvo em disco como `.npz` + `.json`.

Guarda, para cada chunk, o vetor normalizado e os metadados de citação
(documento de origem, posições `start`/`end` e texto). A busca é exata
(força bruta): um produto matriz-vetor, que é a similaridade de cosseno porque
os vetores estão normalizados. Para algumas dezenas de milhares de chunks isso
leva milissegundos; ver "Decisões" no README.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag_eval.chunking import Chunk
from rag_eval.embeddings import normalize

VECTORS_FILE = "vectors.npz"
METADATA_FILE = "chunks.json"
FORMAT_VERSION = 1


class IndexNotFoundError(FileNotFoundError):
    """Não existe índice salvo na pasta indicada."""


class VectorStore:
    """Vetores normalizados + chunks correspondentes, na mesma ordem."""

    def __init__(
        self,
        model_name: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        already_normalized: bool = False,
    ) -> None:
        """Cria o índice. Os vetores são normalizados, a não ser que
        `already_normalized` seja verdadeiro (caso de `load`: normalizar de novo
        mudaria os últimos bits e o índice carregado não seria idêntico ao salvo).
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(chunks) == 0:
            vectors = vectors.reshape(0, vectors.shape[1] if vectors.ndim == 2 else 0)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"{len(chunks)} chunks, mas a matriz de vetores tem shape {vectors.shape}"
            )
        ids = [chunk.id for chunk in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("ids de chunk repetidos no índice")

        self.model_name = model_name
        self.chunks: list[Chunk] = list(chunks)
        self.vectors = vectors if already_normalized else normalize(vectors)
        self._position = {chunk_id: i for i, chunk_id in enumerate(ids)}

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def vector_for(self, chunk_id: str) -> np.ndarray | None:
        """Vetor já calculado para `chunk_id`, ou `None` se não estiver no índice."""
        position = self._position.get(chunk_id)
        return None if position is None else self.vectors[position]

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Os `k` chunks mais similares a `query_vector`, do maior score ao menor.

        O score é a similaridade de cosseno, entre -1 e 1. Empates são
        desempatados pela ordem de inserção, então o resultado é determinístico.
        """
        if k <= 0:
            raise ValueError("k deve ser maior que zero")
        if len(self) == 0:
            return []
        query = normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        if query.shape[0] != self.dim:
            raise ValueError(
                f"vetor da pergunta tem dimensão {query.shape[0]}, o índice tem {self.dim}"
            )
        scores = self.vectors @ query
        # Ordenação estável por -score: empates mantêm a ordem de inserção.
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, folder: str | Path) -> None:
        """Salva em `folder/vectors.npz` e `folder/chunks.json` (cria a pasta)."""
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / VECTORS_FILE, vectors=self.vectors)
        metadata = {
            "format_version": FORMAT_VERSION,
            "model_name": self.model_name,
            "dim": self.dim,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        (root / METADATA_FILE).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: str | Path) -> VectorStore:
        """Carrega um índice salvo com `save`.

        Raises:
            IndexNotFoundError: se a pasta não tiver um índice.
            ValueError: se o formato for de outra versão.
        """
        root = Path(folder)
        if not (root / VECTORS_FILE).is_file() or not (root / METADATA_FILE).is_file():
            raise IndexNotFoundError(f"Índice não encontrado em {root}")

        metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Versão de índice não suportada em {root}; reindexe.")
        with np.load(root / VECTORS_FILE, allow_pickle=False) as data:
            vectors = data["vectors"]
        chunks = [Chunk(**item) for item in metadata["chunks"]]
        return cls(
            model_name=metadata["model_name"],
            chunks=chunks,
            vectors=vectors,
            already_normalized=True,
        )
