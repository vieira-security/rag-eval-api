"""Aplicação FastAPI principal."""

from fastapi import FastAPI

from rag_eval import __version__

app = FastAPI(
    title="rag-eval-api",
    description="API de RAG sobre documentos com citações e avaliação automática.",
    version=__version__,
)


@app.get("/health", tags=["infra"])
def health() -> dict[str, str]:
    """Verifica se a API está no ar."""
    return {"status": "ok"}
