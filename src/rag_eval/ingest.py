"""Ingestão: carrega documentos de texto de uma pasta.

Por enquanto só `.md` e `.txt`. PDF fica para um PR futuro.

Uso pela linha de comando:

    uv run python -m rag_eval.ingest data/sample
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt"})


class DocumentEncodingError(ValueError):
    """Um arquivo suportado não está em UTF-8."""


@dataclass(frozen=True, slots=True)
class Document:
    """Um documento carregado do disco.

    Attributes:
        id: identificador estável: o caminho relativo à pasta de ingestão, com `/`
            como separador (ex.: `politicas/trocas.md`). Não depende de onde o
            repositório foi clonado nem do sistema operacional.
        source_path: caminho do arquivo de origem no disco.
        text: conteúdo completo do arquivo (UTF-8, quebras de linha normalizadas
            para `\\n`). As posições dos chunks se referem a este texto.
    """

    id: str
    source_path: Path
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Carrega recursivamente os arquivos `.md` e `.txt` de `folder`.

    Arquivos com outras extensões são ignorados. O resultado vem ordenado pelo
    id, para que execuções repetidas produzam sempre a mesma sequência.

    Raises:
        NotADirectoryError: se `folder` não existir ou não for uma pasta.
        DocumentEncodingError: se algum arquivo `.md`/`.txt` não estiver em UTF-8.
    """
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Pasta não encontrada: {root}")

    documents = [
        Document(id=path.relative_to(root).as_posix(), source_path=path, text=_read_utf8(path))
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(documents, key=lambda doc: doc.id)


def _read_utf8(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentEncodingError(
            f"{path} não está em UTF-8 (byte inválido na posição {exc.start}). "
            "Converta o arquivo para UTF-8 e tente de novo."
        ) from exc


def main(argv: Sequence[str] | None = None) -> int:
    """Carrega uma pasta, gera os chunks e imprime um resumo."""
    # Import local para evitar import circular (chunking usa Document).
    from rag_eval.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_document

    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.ingest",
        description="Carrega documentos .md/.txt e mostra quantos chunks são gerados.",
    )
    parser.add_argument("folder", type=Path, help="pasta com os documentos")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args(argv)

    try:
        documents = load_documents(args.folder)
    except (NotADirectoryError, DocumentEncodingError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    total_chunks = 0
    for doc in documents:
        chunks = chunk_document(doc, chunk_size=args.chunk_size, overlap=args.overlap)
        total_chunks += len(chunks)
        print(f"  {doc.id}: {len(doc.text)} caracteres, {len(chunks)} chunks")

    print(
        f"{len(documents)} documentos, {total_chunks} chunks "
        f"(chunk_size={args.chunk_size}, overlap={args.overlap})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
