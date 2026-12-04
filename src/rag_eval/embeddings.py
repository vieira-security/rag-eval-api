"""Embeddings: converte textos em vetores.

O resto do projeto depende só da interface `Embedder`. A implementação padrão,
`FastEmbedEmbedder`, roda localmente com ONNX (via fastembed), sem torch e sem
chave de API. Nos testes usamos um embedder falso e determinístico, para não
baixar modelo nenhum.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

# Modelo multilíngue pequeno (384 dimensões, ~220 MB), treinado com português
# entre ~50 idiomas. Justificativa completa no README ("Decisões").
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingError(RuntimeError):
    """O modelo de embeddings falhou (download, carregamento ou execução).

    Attributes:
        model_name: o modelo que falhou.
    """

    def __init__(self, model_name: str, message: str) -> None:
        super().__init__(message)
        self.model_name = model_name


@runtime_checkable
class Embedder(Protocol):
    """Qualquer coisa que transforme textos em vetores.

    Attributes:
        model_name: identifica o modelo. Fica salvo no índice, para não misturar
            vetores de modelos diferentes (nem reaproveitá-los no cache).
    """

    model_name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Devolve uma matriz `(len(texts), dim)` de float32, uma linha por texto."""
        ...


class FastEmbedEmbedder:
    """Embedder local com fastembed (ONNX Runtime, sem torch, sem chave de API).

    O modelo é baixado do Hugging Face na primeira utilização e fica em cache no
    disco (pasta configurável pela variável de ambiente `FASTEMBED_CACHE_PATH`).
    O carregamento é preguiçoso: criar o objeto não baixa nem carrega nada.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._model is None:
            # Import local: importar o pacote rag_eval não deve carregar o ONNX Runtime.
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        vectors = self._model.embed(list(texts), batch_size=self.batch_size)
        return np.asarray(list(vectors), dtype=np.float32)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Normaliza cada linha para norma 1 (linhas nulas continuam nulas).

    Com vetores normalizados, a similaridade de cosseno vira um produto escalar.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"esperava uma matriz 2D, recebi shape {vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
