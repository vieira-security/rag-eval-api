"""LLMs: recebem um prompt e devolvem o texto gerado.

O resto do projeto depende só da interface `LLM`. A implementação padrão,
`OllamaLLM`, conversa com um Ollama local por HTTP (sem chave de API).
`OpenAICompatibleLLM` é opcional e serve para qualquer servidor compatível com a
API de chat da OpenAI (vLLM, LM Studio, llama.cpp server, a própria OpenAI...).
Nos testes usamos um LLM falso e determinístico.

Configuração por variáveis de ambiente (ver `.env.example`); nenhum segredo no código.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import httpx

# Modelo pequeno (~2 GB) com suporte oficial a português. Justificativa no README.
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 120.0


class LLMUnavailableError(RuntimeError):
    """O LLM não respondeu (fora do ar, timeout, modelo ausente, resposta inválida).

    A mensagem é amigável e pode ser mostrada ao usuário.
    """


@runtime_checkable
class LLM(Protocol):
    """Qualquer coisa que transforme um prompt em texto.

    Attributes:
        model_name: identifica o modelo; vai na resposta do `/ask`.
    """

    model_name: str

    def generate(self, prompt: str) -> str:
        """Devolve o texto gerado para `prompt`.

        Raises:
            LLMUnavailableError: se não for possível obter uma resposta.
        """
        ...


class OllamaLLM:
    """LLM local via Ollama (`POST /api/generate`, sem streaming).

    Usa temperatura 0 para respostas o mais estáveis possível (bom para avaliar).
    `client` permite injetar um `httpx.Client` (ex.: com `MockTransport` nos testes).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            response = self._client.post(f"{self.base_url}/api/generate", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(
                f"O Ollama em {self.base_url} demorou demais para responder."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(
                f"Não foi possível conectar ao Ollama em {self.base_url}. "
                "Verifique se ele está rodando (ollama serve)."
            ) from exc

        if response.status_code == 404:
            raise LLMUnavailableError(
                f"O modelo '{self.model_name}' não está disponível no Ollama. "
                f"Baixe-o com: ollama pull {self.model_name}"
            )
        if response.is_error:
            raise LLMUnavailableError(f"O Ollama respondeu com erro HTTP {response.status_code}.")
        try:
            text = response.json()["response"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMUnavailableError("Resposta inesperada do Ollama.") from exc
        if not isinstance(text, str):
            raise LLMUnavailableError("Resposta inesperada do Ollama.")
        return text.strip()


class OpenAICompatibleLLM:
    """LLM opcional via API compatível com a OpenAI (`POST {base_url}/chat/completions`).

    A chave é opcional: servidores locais costumam não exigir nenhuma.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout)
        self._headers = headers

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=self._headers
            )
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(
                f"O LLM em {self.base_url} demorou demais para responder."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(
                f"Não foi possível conectar ao LLM em {self.base_url}."
            ) from exc

        if response.is_error:
            raise LLMUnavailableError(f"O LLM respondeu com erro HTTP {response.status_code}.")
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailableError("Resposta inesperada do LLM.") from exc
        if not isinstance(text, str):
            raise LLMUnavailableError("Resposta inesperada do LLM.")
        return text.strip()


def llm_from_env(env: Mapping[str, str] | None = None) -> LLM:
    """Cria o LLM a partir das variáveis de ambiente (padrão: Ollama local).

    - `LLM_PROVIDER`: `ollama` (padrão) ou `openai`.
    - Ollama: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`.
    - OpenAI-compatível: `OPENAI_BASE_URL` e `OPENAI_MODEL` (obrigatórias nesse
      provedor), `OPENAI_API_KEY` (opcional).
    - `LLM_TIMEOUT_SECONDS`: timeout das chamadas (padrão 120).
    """
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER", "ollama").strip().lower()
    timeout = float(env.get("LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))

    if provider == "ollama":
        return OllamaLLM(
            model_name=env.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=env.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            timeout=timeout,
        )
    if provider == "openai":
        base_url = env.get("OPENAI_BASE_URL")
        model = env.get("OPENAI_MODEL")
        if not base_url or not model:
            raise ValueError("LLM_PROVIDER=openai exige OPENAI_BASE_URL e OPENAI_MODEL")
        return OpenAICompatibleLLM(
            model_name=model,
            base_url=base_url,
            api_key=env.get("OPENAI_API_KEY") or None,
            timeout=timeout,
        )
    raise ValueError(f"LLM_PROVIDER desconhecido: '{provider}' (use 'ollama' ou 'openai')")
