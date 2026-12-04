"""CLI de indexação: documentos -> chunks -> embeddings -> índice em disco.

Uso:

    uv run python -m rag_eval.index data/sample

Se já houver um índice na pasta de destino, os embeddings dos chunks cujo id
não mudou são reaproveitados (cache por id de chunk).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_eval.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_documents
from rag_eval.embeddings import Embedder, FastEmbedEmbedder
from rag_eval.ingest import DocumentEncodingError, load_documents
from rag_eval.retrieval import build_index
from rag_eval.vector_store import IndexNotFoundError, VectorStore

DEFAULT_INDEX_DIR = Path(".index")


def load_previous(index_dir: Path) -> VectorStore | None:
    """Índice anterior para servir de cache, ou `None` se não houver um utilizável."""
    try:
        return VectorStore.load(index_dir)
    except (IndexNotFoundError, ValueError):
        return None


def main(argv: Sequence[str] | None = None, embedder: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.index",
        description="Gera (ou atualiza) o índice vetorial dos documentos de uma pasta.",
    )
    parser.add_argument("folder", type=Path, help="pasta com os documentos .md/.txt")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args(argv)

    try:
        documents = load_documents(args.folder)
        chunks = chunk_documents(documents, chunk_size=args.chunk_size, overlap=args.overlap)
    except (NotADirectoryError, DocumentEncodingError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    embedder = embedder or FastEmbedEmbedder()
    try:
        store, stats = build_index(chunks, embedder, previous=load_previous(args.index_dir))
    except Exception as exc:  # falha ao baixar/rodar o modelo: mensagem sem traceback
        print(f"Erro ao calcular embeddings com '{embedder.model_name}': {exc}", file=sys.stderr)
        return 1
    store.save(args.index_dir)

    print(
        f"{len(documents)} documentos, {len(chunks)} chunks "
        f"(chunk_size={args.chunk_size}, overlap={args.overlap})"
    )
    print(f"Modelo: {embedder.model_name}")
    print(f"Embeddings: {stats.computed} calculados, {stats.reused} reaproveitados do cache")
    print(f"Índice salvo em {args.index_dir.as_posix()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
