import json
from pathlib import Path

import pytest

from rag_eval.eval_dataset import (
    DatasetError,
    EvalItem,
    load_dataset,
    validate_against_documents,
)
from rag_eval.ingest import Document, load_documents

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "eval" / "questions.jsonl"
SAMPLE_DIR = ROOT / "data" / "sample"


def write_jsonl(path: Path, rows: list[object]) -> Path:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), "utf-8")
    return path


def test_real_dataset_is_consistent_with_sample_documents() -> None:
    items = load_dataset(DATASET)
    documents = load_documents(SAMPLE_DIR)

    assert validate_against_documents(items, documents) == []
    assert 12 <= len(items) <= 15
    out_of_scope = [item for item in items if item.out_of_scope]
    assert 3 <= len(out_of_scope) <= 4
    # As 3 fontes de exemplo têm perguntas.
    assert {item.expected_document for item in items if not item.out_of_scope} == {
        document.id for document in documents
    }


def test_real_dataset_key_facts_are_unambiguous() -> None:
    """O trecho-chave aparece uma única vez no documento: o chunk certo é bem definido."""
    texts = {document.id: document.text for document in load_documents(SAMPLE_DIR)}
    for item in load_dataset(DATASET):
        if not item.out_of_scope:
            assert texts[item.expected_document].count(item.key_fact) == 1, item.id


def test_load_dataset_parses_both_kinds(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "q.jsonl",
        [
            {"id": "a", "question": "P?", "expected_document": "d.md", "key_fact": "12h"},
            {"id": "b", "question": "Q?", "expected_answer": "não sei"},
        ],
    )

    assert load_dataset(path) == [
        EvalItem("a", "P?", "d.md", "12h"),
        EvalItem("b", "Q?"),
    ]
    assert load_dataset(path)[1].out_of_scope


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "a", "question": "P?", "expected_document": "d.md"}, "campos"),
        ({"id": "a", "question": "P?", "expected_answer": "talvez"}, "só aceita"),
        ({"id": "a", "question": " ", "expected_answer": "não sei"}, "não vazio"),
        (
            {"id": "a", "question": "P?", "expected_document": "d", "key_fact": "x", "extra": 1},
            "campos",
        ),
        (["não", "é", "objeto"], "objeto JSON"),
    ],
)
def test_load_dataset_rejects_invalid_rows(tmp_path: Path, row: object, message: str) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [row])

    with pytest.raises(DatasetError, match=message):
        load_dataset(path)


def test_load_dataset_rejects_bad_json_repeated_ids_and_empty_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="bad.jsonl:1: JSON inválido"):
        load_dataset(bad)

    row = {"id": "a", "question": "P?", "expected_answer": "não sei"}
    with pytest.raises(DatasetError, match="ids repetidos: a"):
        load_dataset(write_jsonl(tmp_path / "rep.jsonl", [row, row]))

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="vazio"):
        load_dataset(empty)


def test_validate_reports_missing_document_and_missing_key_fact() -> None:
    documents = [Document(id="d.md", source_path=Path("d.md"), text="Abrimos às 12h.")]
    items = [
        EvalItem("ok", "P?", "d.md", "12h"),
        EvalItem("sem-fato", "P?", "d.md", "13h"),
        EvalItem("sem-doc", "P?", "x.md", "12h"),
        EvalItem("fora", "P?"),
    ]

    assert validate_against_documents(items, documents) == [
        "sem-fato: '13h' não aparece em 'd.md'",
        "sem-doc: documento 'x.md' não existe",
    ]
