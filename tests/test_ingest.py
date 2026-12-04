from pathlib import Path

import pytest

from rag_eval.ingest import Document, load_documents, main

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def test_load_sample_folder() -> None:
    documents = load_documents(SAMPLE_DIR)

    assert [doc.id for doc in documents] == [
        "horario-e-contato.txt",
        "politica-de-trocas.md",
        "programa-de-fidelidade.md",
    ]
    for doc in documents:
        assert isinstance(doc, Document)
        assert doc.source_path.is_file()
        assert doc.text.strip()


def test_ignores_unsupported_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("markdown", encoding="utf-8")
    (tmp_path / "b.TXT").write_text("texto", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "d.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sem_extensao").write_text("x", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert [doc.id for doc in documents] == ["a.md", "b.TXT"]


def test_loads_subfolders_with_posix_ids(tmp_path: Path) -> None:
    sub = tmp_path / "politicas"
    sub.mkdir()
    (sub / "trocas.md").write_text("conteúdo", encoding="utf-8")

    (doc,) = load_documents(tmp_path)

    assert doc.id == "politicas/trocas.md"
    assert doc.text == "conteúdo"


def test_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load_documents(tmp_path / "nao-existe")


def test_cli_prints_summary(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([str(SAMPLE_DIR)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "3 documentos" in out
    assert "chunks" in out


def test_cli_missing_folder_returns_error(tmp_path: Path) -> None:
    assert main([str(tmp_path / "nao-existe")]) == 1
