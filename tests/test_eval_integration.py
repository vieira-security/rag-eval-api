"""Avaliação com modelos reais. Fora do CI padrão.

- `uv run pytest -m slow`: só recuperação, com o modelo real de embeddings.
- `uv run pytest -m ollama`: recuperação + geração, com o Ollama de verdade (também
  usa o modelo real de embeddings).
"""

import json
from pathlib import Path

import pytest

from rag_eval import evaluate

ROOT = Path(__file__).resolve().parent.parent


def run(tmp_path: Path, *extra: str) -> dict:
    output = tmp_path / "eval.json"
    code = evaluate.main(
        [
            "--docs", str(ROOT / "data" / "sample"),
            "--dataset", str(ROOT / "data" / "eval" / "questions.jsonl"),
            "--index-dir", str(tmp_path / ".index"),
            "--output", str(output),
            *extra,
        ]
    )  # fmt: skip
    assert code == 0
    return json.loads(output.read_text("utf-8"))


@pytest.mark.slow
def test_real_retrieval_metrics(tmp_path: Path) -> None:
    report = run(tmp_path, "--no-llm")

    # Piso folgado: serve para pegar quebra grosseira, não para medir qualidade.
    assert report["retrieval"]["recall@3"] >= 0.7
    assert report["retrieval"]["mrr"] >= 0.5


# Também baixa o modelo de embeddings, mas fica só em `-m ollama` para `-m slow`
# continuar rodando sem Ollama.
@pytest.mark.ollama
def test_real_end_to_end_metrics(tmp_path: Path) -> None:
    report = run(tmp_path)

    assert report["generation"] is not None
    assert report["generation"]["answer_contains_fact"] >= 0.5
