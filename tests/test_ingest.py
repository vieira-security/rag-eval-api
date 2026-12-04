from pathlib import Path

import pytest

from rag_eval.ingest import Document, DocumentEncodingError, load_documents, main

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"

# Saída exata documentada no README (seção "Ingestão e chunking").
EXPECTED_CLI_OUTPUT = """\
  horario-e-contato.txt: 832 caracteres, 2 chunks
  politica-de-trocas.md: 1452 caracteres, 3 chunks
  programa-de-fidelidade.md: 1108 caracteres, 2 chunks
3 documentos, 7 chunks (chunk_size=800, overlap=150)
"""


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


def test_cli_output_matches_readme(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([str(SAMPLE_DIR)])

    assert exit_code == 0
    assert capsys.readouterr().out == EXPECTED_CLI_OUTPUT
    assert EXPECTED_CLI_OUTPUT in (ROOT / "README.md").read_text(encoding="utf-8")


def test_non_utf8_file_raises_clear_error(tmp_path: Path) -> None:
    (tmp_path / "latin1.md").write_bytes("Política de trocas".encode("latin-1"))

    with pytest.raises(DocumentEncodingError, match="latin1.md não está em UTF-8"):
        load_documents(tmp_path)


def test_cli_non_utf8_file_shows_friendly_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "ok.md").write_text("texto", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("promoção".encode("latin-1"))

    exit_code = main([str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Erro: ")
    assert "latin1.txt não está em UTF-8" in captured.err
    assert "Traceback" not in captured.err


def test_cli_missing_folder_returns_error(tmp_path: Path) -> None:
    assert main([str(tmp_path / "nao-existe")]) == 1
