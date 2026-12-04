"""POST /ask com retriever e LLM trocados por injeção de dependência (sem rede/modelo)."""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import FakeEmbedder, FakeLLM
from rag_eval.chunking import chunk_documents
from rag_eval.generation import UNKNOWN_ANSWER
from rag_eval.ingest import load_documents
from rag_eval.llm import OllamaLLM
from rag_eval.main import AskResponse, CitationOut, app, get_llm, get_retriever
from rag_eval.retrieval import Retriever, build_index

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


class BrokenEmbedder:
    """Embedder falso que falha como o fastembed sem conseguir baixar o modelo."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def embed(self, texts):
        raise RuntimeError(f"Could not download model {self.model_name} from any source.")


@pytest.fixture
def retriever(fake_embedder: FakeEmbedder) -> Retriever:
    store, _ = build_index(chunk_documents(load_documents(SAMPLE_DIR)), fake_embedder)
    return Retriever(store, fake_embedder)


@pytest.fixture
def client() -> Iterator[TestClient]:
    # raise_server_exceptions=False: um erro não tratado viraria 500, como em produção.
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def use(retriever: Retriever | None = None, llm=None) -> None:
    if retriever is not None:
        app.dependency_overrides[get_retriever] = lambda: retriever
    if llm is not None:
        app.dependency_overrides[get_llm] = lambda: llm


def test_ask_returns_answer_with_citations(
    client: TestClient, retriever: Retriever, fake_llm: FakeLLM
) -> None:
    fake_llm.reply = "Trocas de livros em até 30 dias [1]. Fonte inexistente [5]."
    use(retriever, fake_llm)

    response = client.post(
        "/ask", json={"question": "prazo para trocar livro com nota fiscal", "top_k": 2}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == fake_llm.reply
    assert body["invalid_citations"] == [5]
    assert body["unknown"] is False
    assert (body["model"], body["top_k"]) == ("fake-llm", 2)
    (citation,) = body["citations"]
    assert set(citation) == {"n", "document_id", "start", "end", "snippet", "score", "chunk_id"}
    assert citation["n"] == 1
    assert citation["document_id"] == "politica-de-trocas.md"
    document = (SAMPLE_DIR / citation["document_id"]).read_text(encoding="utf-8")
    assert document[citation["start"] : citation["end"]] == citation["snippet"]
    assert fake_llm.prompts[0].count("(documento:") == 2


def test_ask_uses_default_top_k(
    client: TestClient, retriever: Retriever, fake_llm: FakeLLM
) -> None:
    use(retriever, fake_llm)

    response = client.post("/ask", json={"question": "horário de domingo"})

    assert response.status_code == 200
    assert response.json()["top_k"] == 3
    assert fake_llm.prompts[0].count("(documento:") == 3


def test_ask_unknown_answer(client: TestClient, retriever: Retriever) -> None:
    use(retriever, FakeLLM(reply=UNKNOWN_ANSWER))

    body = client.post("/ask", json={"question": "Qual a capital da Mongólia?"}).json()

    assert body["answer"] == UNKNOWN_ANSWER
    assert body["unknown"] is True
    assert body["citations"] == []


def test_ask_without_index_asks_to_run_index(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_llm: FakeLLM
) -> None:
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "nao-existe"))
    use(llm=fake_llm)  # retriever real: lê o índice do disco

    response = client.post("/ask", json={"question": "oi"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Índice não encontrado" in detail
    assert "python -m rag_eval.index data/sample" in detail
    assert fake_llm.prompts == []


def test_ask_with_llm_offline_returns_503_without_traceback(
    client: TestClient, retriever: Retriever
) -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    llm = OllamaLLM(client=httpx.Client(transport=httpx.MockTransport(offline)))
    use(retriever, llm)

    response = client.post("/ask", json={"question": "horário de domingo"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail.startswith("LLM indisponível: Não foi possível conectar ao Ollama")
    assert "Traceback" not in response.text


def test_ask_with_embedding_model_failure_returns_503_without_traceback(
    client: TestClient, fake_embedder: FakeEmbedder, fake_llm: FakeLLM
) -> None:
    store, _ = build_index(chunk_documents(load_documents(SAMPLE_DIR)), fake_embedder)
    broken = BrokenEmbedder(model_name=fake_embedder.model_name)
    use(Retriever(store, broken), fake_llm)

    response = client.post("/ask", json={"question": "horário de domingo"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail.startswith(
        f"Modelo de embeddings indisponível: não foi possível carregar '{broken.model_name}'"
    )
    assert "uv run python -m rag_eval.index data/sample" in detail
    assert "Could not download" not in response.text  # erro técnico só no log
    assert "Traceback" not in response.text
    assert fake_llm.prompts == []


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": "   "}, {"question": "oi", "top_k": 0}, {"question": "oi", "top_k": 21}],
)
def test_ask_rejects_invalid_input(
    client: TestClient, retriever: Retriever, fake_llm: FakeLLM, payload: dict
) -> None:
    use(retriever, fake_llm)

    assert client.post("/ask", json=payload).status_code == 422
    assert fake_llm.prompts == []


def test_readme_ask_example_matches_api_format() -> None:
    readme = (SAMPLE_DIR.parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("Resposta real com `llama3.2:3b`") :]
    example = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])

    assert list(example) == list(AskResponse.model_fields)
    for citation in example["citations"]:
        assert list(citation) == list(CitationOut.model_fields)
        document = (SAMPLE_DIR / citation["document_id"]).read_text(encoding="utf-8")
        assert document[citation["start"] : citation["end"]] == citation["snippet"]
