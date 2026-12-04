"""Clientes de LLM com transporte HTTP falso (httpx.MockTransport): sem rede."""

import json

import httpx
import pytest

from rag_eval.llm import (
    DEFAULT_OLLAMA_MODEL,
    LLM,
    LLMUnavailableError,
    OllamaLLM,
    OpenAICompatibleLLM,
    llm_from_env,
)


def mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_sends_prompt_and_returns_text() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"response": "  Abre às 12h [1].\n", "done": True})

    llm = OllamaLLM(
        model_name="qwen2.5:3b", base_url="http://ollama:11434/", client=mock_client(handler)
    )

    assert llm.generate("meu prompt") == "Abre às 12h [1]."
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "http://ollama:11434/api/generate"
    assert json.loads(request.content) == {
        "model": "qwen2.5:3b",
        "prompt": "meu prompt",
        "stream": False,
        "options": {"temperature": 0},
    }


def test_ollama_offline_raises_friendly_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    llm = OllamaLLM(client=mock_client(handler))

    with pytest.raises(LLMUnavailableError, match="Não foi possível conectar ao Ollama"):
        llm.generate("oi")


def test_ollama_timeout_raises_friendly_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(LLMUnavailableError, match="demorou demais"):
        OllamaLLM(client=mock_client(handler)).generate("oi")


def test_ollama_missing_model_suggests_pull() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'x' not found"})

    llm = OllamaLLM(model_name="x", client=mock_client(handler))

    with pytest.raises(LLMUnavailableError, match="ollama pull x"):
        llm.generate("oi")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="erro interno"),
        httpx.Response(200, text="não é json"),
        httpx.Response(200, json={"outra": "coisa"}),
    ],
)
def test_ollama_bad_responses_raise_friendly_error(response: httpx.Response) -> None:
    llm = OllamaLLM(client=mock_client(lambda request: response))

    with pytest.raises(LLMUnavailableError):
        llm.generate("oi")


def test_openai_compatible_sends_chat_request_with_optional_key() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Resposta [2] "}}]})

    with_key = OpenAICompatibleLLM(
        "modelo", "http://llm/v1/", api_key="chave-de-teste", client=mock_client(handler)
    )
    without_key = OpenAICompatibleLLM("modelo", "http://llm/v1", client=mock_client(handler))

    assert with_key.generate("p") == "Resposta [2]"
    assert without_key.generate("p") == "Resposta [2]"
    first, second = requests
    assert str(first.url) == "http://llm/v1/chat/completions"
    assert first.headers["Authorization"] == "Bearer chave-de-teste"
    assert "Authorization" not in second.headers
    assert json.loads(first.content)["messages"] == [{"role": "user", "content": "p"}]


def test_openai_compatible_offline_raises_friendly_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    llm = OpenAICompatibleLLM("modelo", "http://llm/v1", client=mock_client(handler))

    with pytest.raises(LLMUnavailableError, match="Não foi possível conectar"):
        llm.generate("oi")


def test_llm_from_env_defaults_to_local_ollama() -> None:
    llm = llm_from_env({})

    assert isinstance(llm, OllamaLLM)
    assert isinstance(llm, LLM)
    assert llm.model_name == DEFAULT_OLLAMA_MODEL
    assert llm.base_url == "http://localhost:11434"


def test_llm_from_env_reads_ollama_and_openai_settings() -> None:
    ollama = llm_from_env({"OLLAMA_MODEL": "qwen2.5:3b", "OLLAMA_BASE_URL": "http://gpu:11434"})
    openai = llm_from_env(
        {"LLM_PROVIDER": "openai", "OPENAI_BASE_URL": "http://llm/v1", "OPENAI_MODEL": "m"}
    )

    assert (ollama.model_name, ollama.base_url) == ("qwen2.5:3b", "http://gpu:11434")
    assert isinstance(openai, OpenAICompatibleLLM)
    assert openai.model_name == "m"


@pytest.mark.parametrize(
    "env",
    [{"LLM_PROVIDER": "outro"}, {"LLM_PROVIDER": "openai", "OPENAI_MODEL": "m"}],
)
def test_llm_from_env_rejects_invalid_config(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        llm_from_env(env)
