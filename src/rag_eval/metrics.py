"""Métricas de avaliação: funções puras, fáceis de testar com casos conhecidos.

Recuperação (só perguntas dentro do escopo):
- `rank`: posição (a partir de 1) do primeiro chunk do documento esperado que
  contém o trecho-chave; `None` se nenhum chunk recuperado contém.
- recall@k: fração das perguntas com `rank <= k`.
- MRR: média de `1 / rank` (0 quando não achou).

Geração:
- a resposta contém o trecho-chave;
- a citação sustenta a resposta: algum trecho citado contém o trecho-chave;
- "não sei" certo (fora do escopo) e "não sei" indevido (dentro do escopo).

A comparação de texto ignora maiúsculas, acentos e espaços repetidos.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_eval.generation import Answer, normalize_text
from rag_eval.retrieval import SearchResult


def contains_fact(text: str, key_fact: str) -> bool:
    """`key_fact` aparece em `text`? (sem ligar para maiúsculas, acentos e espaços)."""
    return normalize_text(key_fact) in normalize_text(text)


def first_relevant_rank(
    results: Sequence[SearchResult], expected_document: str, key_fact: str
) -> int | None:
    """Posição (1, 2, ...) do primeiro resultado relevante, ou `None`.

    Relevante = vem do documento esperado e contém o trecho-chave. Achar só o
    documento não basta: o chunk precisa ter o fato que responde a pergunta.
    """
    for rank, result in enumerate(results, start=1):
        if result.document_id == expected_document and contains_fact(result.text, key_fact):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Fração das perguntas cujo chunk relevante está no top-k (0.0 sem perguntas)."""
    if k <= 0:
        raise ValueError("k deve ser maior que zero")
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Média de 1/rank; pergunta sem chunk relevante conta 0 (0.0 sem perguntas)."""
    if not ranks:
        return 0.0
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def answer_contains_fact(answer: Answer, key_fact: str) -> bool:
    """A resposta traz o trecho-chave? Uma resposta "não sei" nunca traz."""
    return not answer.unknown and contains_fact(answer.answer, key_fact)


def citation_supports_answer(answer: Answer, key_fact: str) -> bool:
    """Algum trecho citado contém o trecho-chave?

    É o que `invalid_citations` não mede: a citação pode apontar para uma
    fonte que existe, mas que não tem o fato afirmado na resposta.
    """
    return any(contains_fact(citation.snippet, key_fact) for citation in answer.citations)


def rate(flags: Sequence[bool]) -> float:
    """Fração de verdadeiros (0.0 se a lista estiver vazia)."""
    return sum(flags) / len(flags) if flags else 0.0
