"""CLI de busca: mostra os trechos mais relevantes para uma pergunta.

Uso (depois de gerar o índice com `python -m rag_eval.index`):

    uv run python -m rag_eval.search "Em quantos dias posso trocar um livro?"
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_eval.embeddings import Embedder, FastEmbedEmbedder
from rag_eval.index import DEFAULT_INDEX_DIR
from rag_eval.retrieval import DEFAULT_TOP_K, Retriever, SearchResult
from rag_eval.vector_store import IndexNotFoundError, VectorStore

PREVIEW_CHARS = 160


def format_result(rank: int, result: SearchResult) -> str:
    """Duas linhas: score, origem e posições; depois o começo do trecho."""
    preview = " ".join(result.text.split())
    if len(preview) > PREVIEW_CHARS:
        preview = preview[: PREVIEW_CHARS - 1].rstrip() + "…"
    return (
        f"{rank}. score {result.score:.4f} | {result.document_id} "
        f"[{result.start}:{result.end}] | chunk {result.chunk_id}\n"
        f"   {preview}"
    )


def main(argv: Sequence[str] | None = None, embedder: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.search",
        description="Busca os trechos mais relevantes para uma pergunta no índice local.",
    )
    parser.add_argument("question", help="a pergunta, entre aspas")
    parser.add_argument("-k", "--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args(argv)

    try:
        store = VectorStore.load(args.index_dir)
    except IndexNotFoundError as exc:
        print(
            f"Erro: {exc}. Gere o índice antes com: uv run python -m rag_eval.index data/sample",
            file=sys.stderr,
        )
        return 1

    embedder = embedder or FastEmbedEmbedder(model_name=store.model_name)
    try:
        results = Retriever(store, embedder).search(args.question, k=args.top_k)
    except ValueError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # falha ao baixar/rodar o modelo: mensagem sem traceback
        print(f"Erro ao calcular embeddings com '{embedder.model_name}': {exc}", file=sys.stderr)
        return 1

    print(f"Top {len(results)} de {len(store)} chunks para: {args.question}\n")
    for rank, result in enumerate(results, start=1):
        print(format_result(rank, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
