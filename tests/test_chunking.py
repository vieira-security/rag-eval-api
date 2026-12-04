import random
from pathlib import Path

import pytest

from rag_eval.chunking import Chunk, chunk_document, chunk_documents
from rag_eval.ingest import Document, load_documents

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

PARAGRAPHS = [
    "O primeiro parágrafo fala sobre prazos de troca. Ele tem algumas frases curtas.",
    "O segundo parágrafo explica o reembolso! Há detalhes sobre formas de pagamento.",
    "O terceiro parágrafo lista exceções; revistas e cartões-presente não são trocados.",
    "O quarto parágrafo encerra o documento? Sim, e agradece a leitura do cliente.",
]
LONG_TEXT = "\n\n".join(PARAGRAPHS * 5)


def make_doc(text: str, doc_id: str = "doc.md") -> Document:
    return Document(id=doc_id, source_path=Path(doc_id), text=text)


def assert_positions_match(doc: Document, chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert doc.text[chunk.start : chunk.end] == chunk.text
        assert chunk.document_id == doc.id


@pytest.mark.parametrize("chunk_size", [50, 120, 300, 1000])
def test_chunks_respect_max_size(chunk_size: int) -> None:
    doc = make_doc(LONG_TEXT)

    chunks = chunk_document(doc, chunk_size=chunk_size, overlap=chunk_size // 5)

    assert chunks
    assert all(0 < len(chunk.text) <= chunk_size for chunk in chunks)


@pytest.mark.parametrize(("chunk_size", "overlap"), [(120, 30), (300, 60), (200, 0)])
def test_positions_match_original_text(chunk_size: int, overlap: int) -> None:
    doc = make_doc(LONG_TEXT)

    chunks = chunk_document(doc, chunk_size=chunk_size, overlap=overlap)

    assert_positions_match(doc, chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("suffix", ["", "\n", "   \n\n"])
def test_chunks_cover_whole_document(suffix: str) -> None:
    doc = make_doc(LONG_TEXT + suffix)

    chunks = chunk_document(doc, chunk_size=150, overlap=30)

    assert chunks[0].start == 0
    assert chunks[-1].end == len(doc.text.rstrip())
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        # Sem buracos: o próximo começa antes do fim do anterior, ou logo depois
        # dele, pulando apenas espaços.
        assert nxt.start > prev.start
        assert nxt.end > prev.end
        assert doc.text[prev.end : nxt.start].strip() == ""


def test_overlap_between_consecutive_chunks() -> None:
    doc = make_doc(LONG_TEXT)
    overlap = 40

    chunks = chunk_document(doc, chunk_size=200, overlap=overlap)

    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        shared = prev.end - nxt.start
        assert 0 < shared <= overlap
        assert prev.text.endswith(doc.text[nxt.start : prev.end])
        assert nxt.text.startswith(doc.text[nxt.start : prev.end])


def test_zero_overlap_has_no_shared_text() -> None:
    doc = make_doc(LONG_TEXT)

    chunks = chunk_document(doc, chunk_size=200, overlap=0)

    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start >= prev.end


def test_prefers_paragraph_breaks() -> None:
    first = "a" * 60
    second = "b" * 60
    doc = make_doc(f"{first}\n\n{second}")

    chunks = chunk_document(doc, chunk_size=100, overlap=0)

    assert [c.text for c in chunks] == [first, second]


def test_prefers_sentence_breaks_over_words() -> None:
    doc = make_doc("Frase um tem palavras. Frase dois tem mais palavras aqui")

    chunks = chunk_document(doc, chunk_size=40, overlap=0)

    assert chunks[0].text == "Frase um tem palavras."


def test_text_without_spaces_is_cut_hard() -> None:
    doc = make_doc("x" * 250)

    chunks = chunk_document(doc, chunk_size=100, overlap=10)

    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[-1].end == 250
    assert_positions_match(doc, chunks)


def test_short_document_is_single_chunk() -> None:
    doc = make_doc("  Texto curto.  \n")

    (chunk,) = chunk_document(doc, chunk_size=100, overlap=10)

    assert chunk.text == "Texto curto."
    assert (chunk.start, chunk.end) == (2, 14)


@pytest.mark.parametrize("text", ["", "   \n\n\t  "])
def test_empty_document_has_no_chunks(text: str) -> None:
    assert chunk_document(make_doc(text)) == []


def test_ids_are_stable_between_runs() -> None:
    first = chunk_documents(load_documents(SAMPLE_DIR), chunk_size=300, overlap=50)
    second = chunk_documents(load_documents(SAMPLE_DIR), chunk_size=300, overlap=50)

    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_id_changes_when_content_changes() -> None:
    (a,) = chunk_document(make_doc("Texto original."))
    (b,) = chunk_document(make_doc("Texto alterado."))
    (c,) = chunk_document(make_doc("Texto original.", doc_id="outro.md"))

    assert len({a.id, b.id, c.id}) == 3


def test_sample_documents_positions_match() -> None:
    for doc in load_documents(SAMPLE_DIR):
        chunks = chunk_document(doc, chunk_size=300, overlap=50)
        assert chunks
        assert_positions_match(doc, chunks)
        assert all(len(c.text) <= 300 for c in chunks)


@pytest.mark.parametrize(("chunk_size", "overlap"), [(0, 0), (-5, 0), (100, -1), (100, 100)])
def test_invalid_parameters(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(make_doc("abc"), chunk_size=chunk_size, overlap=overlap)


def test_invariants_on_random_texts() -> None:
    """Teste de propriedades com textos aleatórios (semente fixa, determinístico)."""
    rng = random.Random(42)
    alphabet = "ab cd.\n! ?;"
    for _ in range(500):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
        chunk_size = rng.randint(1, 60)
        overlap = rng.randint(0, chunk_size - 1)
        doc = make_doc(text)

        chunks = chunk_document(doc, chunk_size=chunk_size, overlap=overlap)

        assert_positions_match(doc, chunks)
        assert all(0 < len(c.text) <= chunk_size for c in chunks)
        for prev, nxt in zip(chunks, chunks[1:], strict=False):
            assert prev.start < nxt.start and prev.end < nxt.end
            assert prev.end - nxt.start <= overlap
            assert text[prev.end : nxt.start].strip() == ""
        if text.strip():
            assert chunks[0].start == len(text) - len(text.lstrip())
            assert chunks[-1].end == len(text.rstrip())
