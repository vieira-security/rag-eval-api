from pathlib import Path

import pytest

from conftest import FakeEmbedder
from rag_eval import index, search
from rag_eval.embeddings import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"

# Saída documentada no README. A saída não depende dos vetores, só do nome do
# modelo, então dá para conferi-la com o embedder falso usando o nome real.
EXPECTED_INDEX_OUTPUT = """\
3 documentos, 7 chunks (chunk_size=800, overlap=150)
Modelo: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
Embeddings: 7 calculados, 0 reaproveitados do cache
Índice salvo em .index/
"""


def run_index(index_dir: Path, embedder: FakeEmbedder) -> int:
    return index.main([str(SAMPLE_DIR), "--index-dir", str(index_dir)], embedder=embedder)


def test_index_cli_output_matches_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    exit_code = index.main([str(SAMPLE_DIR)], embedder=FakeEmbedder(model_name=DEFAULT_MODEL))

    out = capsys.readouterr().out
    assert exit_code == 0
    assert out == EXPECTED_INDEX_OUTPUT
    assert EXPECTED_INDEX_OUTPUT in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (tmp_path / ".index" / "vectors.npz").is_file()
    assert (tmp_path / ".index" / "chunks.json").is_file()


def test_index_cli_reuses_cache_on_second_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    embedder = FakeEmbedder()
    run_index(tmp_path, embedder)
    capsys.readouterr()
    embedder.calls.clear()

    assert run_index(tmp_path, embedder) == 0

    assert "0 calculados, 7 reaproveitados do cache" in capsys.readouterr().out
    assert embedder.calls == []


def test_index_cli_friendly_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert index.main([str(tmp_path / "nao-existe")], embedder=FakeEmbedder()) == 1
    (tmp_path / "latin1.txt").write_bytes("promoção".encode("latin-1"))
    assert index.main([str(tmp_path)], embedder=FakeEmbedder()) == 1

    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "não está em UTF-8" in err


def test_search_cli_prints_top_k_with_origin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    embedder = FakeEmbedder()
    run_index(tmp_path, embedder)
    capsys.readouterr()

    exit_code = search.main(
        ["prazo para trocar livro", "-k", "2", "--index-dir", str(tmp_path)], embedder=embedder
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert out.startswith("Top 2 de 7 chunks para: prazo para trocar livro\n")
    ranked = [line for line in out.splitlines() if line[:3] in ("1. ", "2. ")]
    assert len(ranked) == 2
    assert "politica-de-trocas.md [" in ranked[0]
    assert "score " in ranked[0]
    assert "chunk " in ranked[0]


def test_search_cli_without_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = search.main(["pergunta", "--index-dir", str(tmp_path)], embedder=FakeEmbedder())

    err = capsys.readouterr().err
    assert exit_code == 1
    assert "Índice não encontrado" in err
    assert "python -m rag_eval.index data/sample" in err


def test_search_cli_rejects_other_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_index(tmp_path, FakeEmbedder())

    exit_code = search.main(
        ["pergunta", "--index-dir", str(tmp_path)], embedder=FakeEmbedder(model_name="outro")
    )

    assert exit_code == 1
    assert "reindexe" in capsys.readouterr().err
