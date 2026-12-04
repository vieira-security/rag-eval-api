"""Aplicação FastAPI principal."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from rag_eval import __version__
from rag_eval.embeddings import EmbeddingError, FastEmbedEmbedder
from rag_eval.generation import answer_question
from rag_eval.index import DEFAULT_INDEX_DIR
from rag_eval.llm import LLM, LLMUnavailableError, llm_from_env
from rag_eval.retrieval import DEFAULT_TOP_K, Retriever
from rag_eval.vector_store import METADATA_FILE, IndexNotFoundError, VectorStore

MAX_TOP_K = 20

logger = logging.getLogger(__name__)

app = FastAPI(
    title="rag-eval-api",
    description="API de RAG sobre documentos com citações e avaliação automática.",
    version=__version__,
)


@app.get("/health", tags=["infra"])
def health() -> dict[str, str]:
    """Verifica se a API está no ar."""
    return {"status": "ok"}


# --- Dependências (trocadas nos testes com app.dependency_overrides) ---------


@lru_cache(maxsize=1)
def _load_retriever(index_dir: str, mtime_ns: int) -> Retriever:
    """Carrega índice + embedder uma vez por versão do índice (mtime do chunks.json).

    Reindexar com a API no ar faz a próxima pergunta carregar o índice novo.
    """
    store = VectorStore.load(index_dir)
    return Retriever(store, FastEmbedEmbedder(model_name=store.model_name))


def get_retriever() -> Retriever:
    """Retriever sobre o índice em `RAG_INDEX_DIR` (padrão `.index`)."""
    index_dir = Path(os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR))
    missing = HTTPException(
        status_code=503,
        detail=(
            f"Índice não encontrado em {index_dir}. Gere o índice antes com: "
            "uv run python -m rag_eval.index data/sample"
        ),
    )
    try:
        mtime_ns = (index_dir / METADATA_FILE).stat().st_mtime_ns
        return _load_retriever(str(index_dir), mtime_ns)
    except (FileNotFoundError, IndexNotFoundError):
        raise missing from None
    except ValueError as exc:  # versão de índice antiga, por exemplo
        raise HTTPException(status_code=503, detail=str(exc)) from None


@lru_cache(maxsize=1)
def _llm_from_env() -> LLM:
    return llm_from_env()


def get_llm() -> LLM:
    """LLM configurado pelas variáveis de ambiente (padrão: Ollama local)."""
    try:
        return _llm_from_env()
    except ValueError as exc:
        raise HTTPException(
            status_code=500, detail=f"Configuração de LLM inválida: {exc}"
        ) from None


# --- /ask -------------------------------------------------------------------


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        examples=["A que horas a loja abre no domingo?"]
    )
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


class CitationOut(BaseModel):
    n: int = Field(description="Número da fonte, como aparece na resposta ([n]).")
    document_id: str
    start: int = Field(description="Posição inicial do trecho no documento original.")
    end: int = Field(description="Posição final (exclusiva) do trecho no documento original.")
    snippet: str = Field(description="Texto do trecho: documento[start:end].")
    score: float = Field(description="Similaridade de cosseno com a pergunta.")
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    invalid_citations: list[int] = Field(
        description="Números citados pelo modelo que não correspondem a nenhuma fonte."
    )
    unknown: bool = Field(description="O modelo disse que os documentos não têm a resposta.")
    model: str
    top_k: int


@app.post(
    "/ask",
    tags=["rag"],
    response_model=AskResponse,
    responses={
        503: {
            "description": "Índice não gerado, modelo de embeddings indisponível ou LLM fora do ar."
        }
    },
)
def ask(
    request: AskRequest,
    retriever: Annotated[Retriever, Depends(get_retriever)],
    llm: Annotated[LLM, Depends(get_llm)],
) -> AskResponse:
    """Responde à pergunta usando só os trechos recuperados, com citações [n]."""
    try:
        result = answer_question(request.question, retriever, llm, k=request.top_k)
    except EmbeddingError as exc:
        # O detalhe técnico vai para o log do servidor; o cliente recebe só o que fazer.
        logger.warning("Falha no modelo de embeddings '%s'", exc.model_name, exc_info=exc)
        raise HTTPException(
            status_code=503,
            detail=(
                f"Modelo de embeddings indisponível: não foi possível carregar "
                f"'{exc.model_name}'. Na primeira execução ele é baixado do Hugging Face "
                "(~220 MB) e fica em cache (pasta de FASTEMBED_CACHE_PATH). Verifique a "
                "conexão e o espaço em disco e tente de novo; para baixá-lo antes, rode: "
                "uv run python -m rag_eval.index data/sample"
            ),
        ) from None
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=f"LLM indisponível: {exc}") from None

    return AskResponse(
        answer=result.answer,
        citations=[
            CitationOut(
                n=c.n,
                document_id=c.document_id,
                start=c.start,
                end=c.end,
                snippet=c.snippet,
                score=c.score,
                chunk_id=c.chunk_id,
            )
            for c in result.citations
        ],
        invalid_citations=result.invalid_citations,
        unknown=result.unknown,
        model=result.model,
        top_k=request.top_k,
    )
