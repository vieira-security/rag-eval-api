"""Geração de respostas com citações.

Fluxo: recupera os top-k trechos, monta um prompt que numera as fontes ([1],
[2], ...) e pede para o modelo citar no mesmo formato, chama o LLM e mapeia
cada número citado de volta para o trecho (documento, `start`, `end`, texto).
Números que não correspondem a nenhuma fonte são descartados das citações e
listados em `invalid_citations`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from rag_eval.llm import LLM
from rag_eval.retrieval import DEFAULT_TOP_K, Retriever, SearchResult

UNKNOWN_ANSWER = "Não sei com base nos documentos fornecidos."

PROMPT_TEMPLATE = """\
Você é um assistente que responde perguntas usando APENAS as fontes numeradas abaixo.

Regras:
- Responda em português, de forma curta e direta.
- Use somente as informações das fontes. Não use conhecimento próprio e não invente nada.
- Depois de cada afirmação, cite a fonte usada com o número dela entre colchetes, \
por exemplo [1] ou [2]. Cite apenas números de fontes que aparecem abaixo.
- Se as fontes não contiverem a resposta, responda exatamente: "{unknown}"

Fontes:

{sources}

Pergunta: {question}
Resposta:"""

# [1], [2], [1, 3] e [1,3]. Não casa com [a], [] ou [1-3].
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True, slots=True)
class Citation:
    """Uma fonte citada na resposta, com o trecho exato do documento."""

    n: int
    chunk_id: str
    document_id: str
    start: int
    end: int
    snippet: str
    score: float


@dataclass(frozen=True, slots=True)
class Answer:
    """Resposta final: texto do modelo, citações válidas e citações inválidas."""

    answer: str
    citations: list[Citation]
    invalid_citations: list[int]
    unknown: bool
    model: str


def build_prompt(question: str, sources: Sequence[SearchResult]) -> str:
    """Prompt em português com as fontes numeradas a partir de 1."""
    blocks = [
        f"[{n}] (documento: {source.document_id})\n{source.text.strip()}"
        for n, source in enumerate(sources, start=1)
    ]
    return PROMPT_TEMPLATE.format(
        unknown=UNKNOWN_ANSWER,
        sources="\n\n".join(blocks),
        question=question.strip(),
    )


def extract_citations(
    answer: str, sources: Sequence[SearchResult]
) -> tuple[list[Citation], list[int]]:
    """Mapeia os números citados em `answer` para as fontes.

    Devolve `(citações válidas, números inválidos)`, cada um sem repetição e na
    ordem da primeira aparição. Um número é inválido se não houver fonte com ele
    (ex.: [0] ou [4] quando só há 3 fontes).
    """
    seen: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        for number in match.group(1).split(","):
            n = int(number)
            if n not in seen:
                seen.append(n)

    citations: list[Citation] = []
    invalid: list[int] = []
    for n in seen:
        if 1 <= n <= len(sources):
            source = sources[n - 1]
            citations.append(
                Citation(
                    n=n,
                    chunk_id=source.chunk_id,
                    document_id=source.document_id,
                    start=source.start,
                    end=source.end,
                    snippet=source.text,
                    score=source.score,
                )
            )
        else:
            invalid.append(n)
    return citations, invalid


def normalize_text(text: str) -> str:
    """Minúsculas, sem acentos e com espaços colapsados (para comparar textos)."""
    without_accents = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(without_accents.lower().split())


def is_unknown_answer(answer: str) -> bool:
    """O modelo disse que não sabe? (começa com "não sei", sem ligar para acentos)."""
    return normalize_text(answer).strip(" \"'").startswith("nao sei")


def answer_question(
    question: str, retriever: Retriever, llm: LLM, k: int = DEFAULT_TOP_K
) -> Answer:
    """Recupera os top-k trechos, gera a resposta e extrai as citações.

    Sem nenhum trecho recuperado (índice vazio), responde "não sei" sem chamar o LLM.
    Quando o modelo diz que não sabe, a resposta sai sem citações.

    Raises:
        ValueError: pergunta vazia ou `k` inválido.
        LLMUnavailableError: o LLM não respondeu.
    """
    sources = retriever.search(question, k=k)
    if not sources:
        return Answer(UNKNOWN_ANSWER, [], [], unknown=True, model=llm.model_name)

    text = llm.generate(build_prompt(question, sources))
    if is_unknown_answer(text):
        return Answer(text, [], [], unknown=True, model=llm.model_name)

    citations, invalid = extract_citations(text, sources)
    return Answer(text, citations, invalid, unknown=False, model=llm.model_name)
