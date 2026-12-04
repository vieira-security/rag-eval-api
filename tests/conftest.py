"""Fixtures compartilhadas. Nenhum teste padrão baixa modelo de embeddings."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import pytest


class FakeEmbedder:
    """Embedder determinístico e sem modelo: "bag of words" com hashing.

    Cada palavra (minúscula, sem pontuação) soma 1 numa dimensão escolhida por
    hash. Textos que compartilham palavras ficam próximos, o que basta para
    testar ordenação por similaridade. Conta os textos recebidos, para os
    testes de cache.
    """

    def __init__(self, dim: int = 64, model_name: str = "fake-bow") -> None:
        self.dim = dim
        self.model_name = model_name
        self.calls: list[list[str]] = []

    @property
    def texts_embedded(self) -> int:
        return sum(len(call) for call in self.calls)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(list(texts))
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                matrix[row, bucket] += 1.0
        return matrix


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


class FakeLLM:
    """LLM determinístico e sem rede: devolve sempre `reply` e guarda os prompts."""

    def __init__(self, reply: str = "Resposta de teste [1].", model_name: str = "fake-llm") -> None:
        self.reply = reply
        self.model_name = model_name
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
