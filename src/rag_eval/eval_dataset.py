"""Dataset de avaliação: perguntas sobre `data/sample/` com o fato esperado.

Formato (JSONL, um objeto por linha):

- pergunta dentro do escopo:
  `{"id", "question", "expected_document", "key_fact"}`, em que `key_fact` é
  um trecho curto (ex.: "30 dias corridos") que precisa aparecer no chunk
  certo e na resposta;
- pergunta fora do escopo dos documentos:
  `{"id", "question", "expected_answer": "não sei"}`.

`validate_against_documents` confere que cada `key_fact` existe de verdade no
documento indicado.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_eval.ingest import Document

DEFAULT_DATASET = Path("data/eval/questions.jsonl")
UNKNOWN_EXPECTED = "não sei"

_IN_SCOPE_KEYS = {"id", "question", "expected_document", "key_fact"}
_OUT_OF_SCOPE_KEYS = {"id", "question", "expected_answer"}


class DatasetError(ValueError):
    """Dataset mal formado (linha inválida, campo faltando, id repetido...)."""


@dataclass(frozen=True, slots=True)
class EvalItem:
    """Uma pergunta do dataset.

    Fora do escopo: `expected_document` e `key_fact` são `None` e a resposta
    esperada é "não sei".
    """

    id: str
    question: str
    expected_document: str | None = None
    key_fact: str | None = None

    @property
    def out_of_scope(self) -> bool:
        return self.key_fact is None


def _parse_line(data: object, where: str) -> EvalItem:
    if not isinstance(data, dict):
        raise DatasetError(f"{where}: esperado um objeto JSON")
    keys = set(data)
    if keys not in (_IN_SCOPE_KEYS, _OUT_OF_SCOPE_KEYS):
        raise DatasetError(
            f"{where}: campos {sorted(keys)}; use {sorted(_IN_SCOPE_KEYS)} "
            f"ou {sorted(_OUT_OF_SCOPE_KEYS)}"
        )
    for key, value in data.items():
        if not isinstance(value, str) or not value.strip():
            raise DatasetError(f"{where}: '{key}' precisa ser um texto não vazio")
    if keys == _OUT_OF_SCOPE_KEYS:
        if data["expected_answer"] != UNKNOWN_EXPECTED:
            raise DatasetError(f"{where}: 'expected_answer' só aceita '{UNKNOWN_EXPECTED}'")
        return EvalItem(id=data["id"], question=data["question"])
    return EvalItem(
        id=data["id"],
        question=data["question"],
        expected_document=data["expected_document"],
        key_fact=data["key_fact"],
    )


def load_dataset(path: str | Path) -> list[EvalItem]:
    """Lê o JSONL (linhas em branco são ignoradas), na ordem do arquivo.

    Raises:
        FileNotFoundError: o arquivo não existe.
        DatasetError: alguma linha é inválida, há ids repetidos ou o arquivo está vazio.
    """
    path = Path(path)
    items: list[EvalItem] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.as_posix()}:{number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{where}: JSON inválido ({exc.msg})") from exc
        items.append(_parse_line(data, where))

    if not items:
        raise DatasetError(f"{path.as_posix()}: dataset vazio")
    ids = [item.id for item in items]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise DatasetError(f"{path.as_posix()}: ids repetidos: {', '.join(repeated)}")
    return items


def validate_against_documents(
    items: Sequence[EvalItem], documents: Sequence[Document]
) -> list[str]:
    """Problemas do dataset em relação aos documentos (lista vazia = tudo certo).

    Para cada pergunta do escopo, o documento esperado precisa existir e conter
    o `key_fact` exatamente como está escrito.
    """
    texts = {document.id: document.text for document in documents}
    problems: list[str] = []
    for item in items:
        if item.out_of_scope:
            continue
        text = texts.get(item.expected_document or "")
        if text is None:
            problems.append(f"{item.id}: documento '{item.expected_document}' não existe")
        elif item.key_fact not in text:
            problems.append(
                f"{item.id}: '{item.key_fact}' não aparece em '{item.expected_document}'"
            )
    return problems
