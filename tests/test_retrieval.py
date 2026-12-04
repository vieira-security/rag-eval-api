from dataclasses import replace
from pathlib import Path

import pytest

from conftest import FakeEmbedder
from rag_eval.chunking import Chunk, chunk_documents
from rag_eval.embeddings import EmbeddingError
from rag_eval.ingest import load_documents
from rag_eval.retrieval import Retriever, build_index
from rag_eval.vector_store import VectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return chunk_documents(load_documents(SAMPLE_DIR))


def test_build_index_embeds_every_chunk(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, stats = build_index(sample_chunks, fake_embedder)

    assert len(store) == len(sample_chunks)
    assert stats.computed == len(sample_chunks)
    assert stats.reused == 0


def test_results_sorted_by_score_and_limited_to_k(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)
    retriever = Retriever(store, fake_embedder)

    results = retriever.search("prazo para trocar livro com nota fiscal", k=3)

    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].document_id == "politica-de-trocas.md"
    assert len(retriever.search("livro", k=100)) == len(sample_chunks)


def test_exact_chunk_text_is_the_top_result(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)
    target = sample_chunks[4]

    (top,) = Retriever(store, fake_embedder).search(target.text, k=1)

    assert top.chunk_id == target.id
    assert top.score == pytest.approx(1.0)


def test_results_keep_citation_metadata(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)
    documents = {doc.id: doc for doc in load_documents(SAMPLE_DIR)}

    for result in Retriever(store, fake_embedder).search("pontos de fidelidade", k=5):
        chunk = next(c for c in sample_chunks if c.id == result.chunk_id)
        assert (result.document_id, result.start, result.end, result.text) == (
            chunk.document_id,
            chunk.start,
            chunk.end,
            chunk.text,
        )
        assert documents[result.document_id].text[result.start : result.end] == result.text


def test_saved_index_gives_same_results(
    tmp_path: Path, sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    question = "qual o horário da loja aos domingos?"

    before = Retriever(store, fake_embedder).search(question, k=5)
    after = Retriever(loaded, fake_embedder).search(question, k=5)

    assert after == before


def test_cache_skips_unchanged_chunks(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    first, _ = build_index(sample_chunks, fake_embedder)
    fake_embedder.calls.clear()

    second, stats = build_index(sample_chunks, fake_embedder, previous=first)

    assert fake_embedder.calls == []
    assert (stats.computed, stats.reused) == (0, len(sample_chunks))
    assert second.chunks == first.chunks


def test_cache_embeds_only_new_or_changed_chunks(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    first, _ = build_index(sample_chunks, fake_embedder)
    fake_embedder.calls.clear()
    changed = replace(sample_chunks[0], id="novo-id", text="texto alterado")
    removed = sample_chunks[-1]
    new_chunks = [changed, *sample_chunks[1:-1]]

    store, stats = build_index(new_chunks, fake_embedder, previous=first)

    assert fake_embedder.calls == [["texto alterado"]]
    assert (stats.computed, stats.reused) == (1, len(new_chunks) - 1)
    assert store.vector_for(removed.id) is None


def test_cache_ignored_when_model_changes(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    first, _ = build_index(sample_chunks, fake_embedder)
    other = FakeEmbedder(model_name="outro-modelo")

    _, stats = build_index(sample_chunks, other, previous=first)

    assert (stats.computed, stats.reused) == (len(sample_chunks), 0)


def test_empty_index(fake_embedder: FakeEmbedder) -> None:
    store, stats = build_index([], fake_embedder)

    assert len(store) == 0
    assert (stats.computed, stats.reused) == (0, 0)
    assert fake_embedder.calls == []
    assert Retriever(store, fake_embedder).search("qualquer coisa") == []


def test_retriever_rejects_other_model_and_bad_input(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)

    with pytest.raises(ValueError, match="reindexe"):
        Retriever(store, FakeEmbedder(model_name="outro-modelo"))
    retriever = Retriever(store, fake_embedder)
    with pytest.raises(ValueError):
        retriever.search("   ")
    with pytest.raises(ValueError):
        retriever.search("livro", k=0)


def test_search_wraps_embedder_failure(
    sample_chunks: list[Chunk], fake_embedder: FakeEmbedder
) -> None:
    store, _ = build_index(sample_chunks, fake_embedder)
    retriever = Retriever(store, fake_embedder)

    def broken(texts):
        raise RuntimeError("sem rede")

    fake_embedder.embed = broken

    with pytest.raises(EmbeddingError, match="sem rede") as info:
        retriever.search("livro")
    assert info.value.model_name == fake_embedder.model_name
