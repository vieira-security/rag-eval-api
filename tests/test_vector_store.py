from pathlib import Path

import numpy as np
import pytest

from rag_eval.chunking import Chunk
from rag_eval.vector_store import IndexNotFoundError, VectorStore


def make_chunk(i: int, doc: str = "doc.md") -> Chunk:
    return Chunk(id=f"c{i}", document_id=doc, index=i, start=i * 10, end=i * 10 + 5, text=f"t{i}")


def make_store() -> VectorStore:
    chunks = [make_chunk(i) for i in range(4)]
    vectors = np.array(
        [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [-1, 0, 0]],
        dtype=np.float32,
    )
    return VectorStore(model_name="m", chunks=chunks, vectors=vectors)


def test_search_orders_by_cosine_similarity() -> None:
    results = make_store().search(np.array([1.0, 0.0, 0.0]), k=4)

    assert [chunk.id for chunk, _ in results] == ["c0", "c1", "c2", "c3"]
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0)
    assert scores[-1] == pytest.approx(-1.0)


def test_scores_ignore_vector_magnitude() -> None:
    store = make_store()

    (_, score_small), *_ = store.search(np.array([2.0, 0.0, 0.0]), k=1)
    (_, score_big), *_ = store.search(np.array([200.0, 0.0, 0.0]), k=1)

    assert score_small == pytest.approx(score_big) == pytest.approx(1.0)


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (4, 4), (10, 4)])
def test_top_k_limits_results(k: int, expected: int) -> None:
    assert len(make_store().search(np.array([0.0, 1.0, 0.0]), k=k)) == expected


def test_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        make_store().search(np.array([1.0, 0.0, 0.0]), k=0)


def test_wrong_query_dimension_raises() -> None:
    with pytest.raises(ValueError, match="dimensão"):
        make_store().search(np.array([1.0, 0.0]), k=1)


def test_empty_store_returns_nothing(tmp_path: Path) -> None:
    store = VectorStore(model_name="m", chunks=[], vectors=np.zeros((0, 0)))

    assert len(store) == 0
    assert store.search(np.array([1.0, 0.0]), k=3) == []

    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 0
    assert loaded.search(np.array([1.0]), k=3) == []


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    store = make_store()
    query = np.array([0.5, 0.5, 0.1])

    store.save(tmp_path / "idx")
    loaded = VectorStore.load(tmp_path / "idx")

    assert loaded.model_name == store.model_name
    assert loaded.chunks == store.chunks
    np.testing.assert_array_equal(loaded.vectors, store.vectors)
    assert loaded.search(query, k=4) == store.search(query, k=4)


def test_load_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError):
        VectorStore.load(tmp_path / "nada")


def test_rejects_mismatched_shapes_and_duplicate_ids() -> None:
    with pytest.raises(ValueError):
        VectorStore(model_name="m", chunks=[make_chunk(0)], vectors=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="repetidos"):
        VectorStore(model_name="m", chunks=[make_chunk(0), make_chunk(0)], vectors=np.ones((2, 3)))
