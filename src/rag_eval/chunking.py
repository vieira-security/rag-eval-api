"""Chunking: divide documentos em trechos com sobreposição.

Cada chunk guarda a posição inicial e final no texto original do documento,
de forma que `document.text[chunk.start:chunk.end] == chunk.text`. Isso permite,
mais adiante, citar exatamente o trecho usado na resposta.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_eval.ingest import Document

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150

# Separadores em ordem de preferência: parágrafo, quebra de linha, fim de frase,
# e por último qualquer espaço (para não cortar palavras ao meio).
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", " ")


@dataclass(frozen=True, slots=True)
class Chunk:
    """Um trecho de um documento.

    Attributes:
        id: identificador estável, derivado do documento, da posição e do texto.
            O mesmo documento com os mesmos parâmetros gera sempre os mesmos ids.
        document_id: id do `Document` de origem.
        index: posição do chunk dentro do documento (0, 1, 2, ...).
        start: posição inicial (inclusiva) no texto original do documento.
        end: posição final (exclusiva) no texto original do documento.
        text: o trecho em si, igual a `document.text[start:end]`.
    """

    id: str
    document_id: str
    index: int
    start: int
    end: int
    text: str


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Divide um documento em chunks de no máximo `chunk_size` caracteres.

    Chunks consecutivos compartilham até `overlap` caracteres. Quando possível,
    o corte acontece em fim de parágrafo, de linha ou de frase; senão, em um
    espaço; e só em último caso no meio de uma palavra. Espaços nas bordas de
    cada chunk são descartados (ajustando `start`/`end`), e documentos vazios ou
    só com espaços não geram chunks.

    Raises:
        ValueError: se `chunk_size <= 0`, `overlap < 0` ou `overlap >= chunk_size`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero")
    if overlap < 0:
        raise ValueError("overlap não pode ser negativo")
    if overlap >= chunk_size:
        raise ValueError("overlap deve ser menor que chunk_size")

    text = document.text
    n = len(text)
    chunks: list[Chunk] = []
    start = _skip_spaces(text, 0)
    # Primeiro caractere ainda não coberto: o chunk atual precisa incluí-lo,
    # senão ficaria contido no anterior.
    must_include = start

    while start < n:
        if must_include >= start + chunk_size:
            # Um bloco de espaços maior que a sobreposição separa os chunks:
            # não há o que sobrepor, então recomeça no próximo texto.
            start = must_include

        hard_end = start + chunk_size
        if hard_end >= n:
            raw_end = n
        else:
            min_end = max(start + max(overlap + 1, chunk_size // 2), must_include + 1)
            raw_end = _find_break(text, start, hard_end, min_end=min_end)

        # Descarta espaços no fim do chunk.
        end = raw_end
        while end > start and text[end - 1].isspace():
            end -= 1

        chunk_text = text[start:end]
        chunks.append(
            Chunk(
                id=_chunk_id(document.id, start, end, chunk_text),
                document_id=document.id,
                index=len(chunks),
                start=start,
                end=end,
                text=chunk_text,
            )
        )

        must_include = _skip_spaces(text, raw_end)
        if must_include >= n:
            break  # o que sobrou depois do chunk, se algo, é só espaço
        # `max` garante que o laço sempre avança, mesmo em textos patológicos.
        start = _skip_spaces(text, max(_next_start(text, end, overlap), start + 1))

    return chunks


def _skip_spaces(text: str, pos: int) -> int:
    """Primeira posição a partir de `pos` que não é espaço (ou `len(text)`)."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Aplica `chunk_document` a cada documento e junta os resultados."""
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document, chunk_size=chunk_size, overlap=overlap)
    ]


def _find_break(text: str, start: int, hard_end: int, min_end: int) -> int:
    """Escolhe onde cortar o chunk que vai de `start` até no máximo `hard_end`.

    Procura o separador de maior prioridade cujo fim caia em `[min_end, hard_end]`.
    `min_end` evita chunks muito pequenos e garante que o próximo chunk avance.
    """
    for sep in _SEPARATORS:
        pos = text.rfind(sep, min_end - len(sep), hard_end)
        if pos != -1:
            return pos + len(sep)
    return hard_end


def _next_start(text: str, end: int, overlap: int) -> int:
    """Início do próximo chunk: `overlap` caracteres antes de `end`.

    Avança até o começo da próxima palavra para não começar no meio dela; isso
    pode deixar a sobreposição real um pouco menor que `overlap`, nunca maior.
    """
    candidate = end - overlap
    if candidate <= 0:
        return 0
    if overlap == 0 or text[candidate - 1].isspace():
        return candidate
    for i in range(candidate, end):
        if text[i].isspace():
            return i + 1
    return candidate


def _chunk_id(document_id: str, start: int, end: int, text: str) -> str:
    payload = f"{document_id}\x00{start}\x00{end}\x00{text}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]
