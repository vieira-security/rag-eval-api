import json
import re
from pathlib import Path

import pytest

from conftest import FakeEmbedder, FakeLLM
from rag_eval import evaluate, index
from rag_eval.eval_dataset import EvalItem, load_dataset
from rag_eval.generation import UNKNOWN_ANSWER
from rag_eval.llm import LLMUnavailableError
from rag_eval.metrics import mean_reciprocal_rank, recall_at_k
from rag_eval.retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"
DATASET = ROOT / "data" / "eval" / "questions.jsonl"
ITEMS = {item.id: item for item in load_dataset(DATASET)}

_SOURCE_RE = re.compile(
    r"^\[(\d+)\] \(documento: [^)]*\)\n(.*?)(?=\n\n\[\d+\] \(documento|\n\nPergunta:)", re.S | re.M
)


class OracleLLM:
    """LLM falso que "sabe" o dataset: responde o trecho-chave citando a fonte do prompt
    que o contém (ou a [1], se nenhuma contém) e diz "não sei" fora do escopo."""

    model_name = "oracle"

    def __init__(self, items: dict[str, EvalItem]) -> None:
        self.by_question = {item.question: item for item in items.values()}

    def generate(self, prompt: str) -> str:
        question = prompt.rsplit("Pergunta: ", 1)[1].split("\n", 1)[0]
        item = self.by_question[question]
        if item.out_of_scope:
            return UNKNOWN_ANSWER
        sources = {int(n): text for n, text in _SOURCE_RE.findall(prompt)}
        n = next((n for n, text in sources.items() if item.key_fact in text), 1)
        return f"Segundo a política, {item.key_fact} [{n}]."


class BrokenLLM:
    model_name = "quebrado"

    def generate(self, prompt: str) -> str:
        raise LLMUnavailableError("Não foi possível conectar ao Ollama.")


def run(tmp_path: Path, *extra: str, llm=None, embedder=None) -> tuple[int, dict | None]:
    output = tmp_path / "reports" / "eval.json"
    code = evaluate.main(
        [
            "--docs",
            str(SAMPLE_DIR),
            "--dataset",
            str(DATASET),
            "--index-dir",
            str(tmp_path / ".index"),
            "--output",
            str(output),
            *extra,
        ],
        embedder=embedder or FakeEmbedder(),
        llm=llm,
    )
    report = json.loads(output.read_text("utf-8")) if output.exists() else None
    return code, report


def test_report_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, report = run(tmp_path, llm=OracleLLM(ITEMS))

    assert code == 0
    assert set(report) == {"config", "retrieval", "generation", "questions"}
    assert report["config"] == {
        "dataset": DATASET.as_posix(),
        "docs": SAMPLE_DIR.as_posix(),
        "questions": 15,
        "in_scope_questions": 11,
        "out_of_scope_questions": 4,
        "chunks": 7,
        "chunk_size": 800,
        "overlap": 150,
        "top_k": 3,
        "embedding_model": "fake-bow",
        "llm_model": "oracle",
    }
    assert set(report["retrieval"]) == {"questions", "recall@1", "recall@3", "mrr"}
    assert set(report["generation"]) == {
        "in_scope_questions",
        "out_of_scope_questions",
        "answer_contains_fact",
        "citation_supports_answer",
        "false_unknown_rate",
        "unknown_accuracy",
        "invalid_citation_rate",
    }
    assert [q["id"] for q in report["questions"]] == list(ITEMS)

    first = report["questions"][0]
    assert set(first) == {
        "id",
        "question",
        "out_of_scope",
        "expected_document",
        "key_fact",
        "retrieval",
        "generation",
    }
    assert len(first["retrieval"]["top_k"]) == 3
    assert set(first["retrieval"]["top_k"][0]) == {
        "document_id",
        "start",
        "end",
        "score",
        "has_key_fact",
    }
    assert set(first["generation"]) == {
        "answer",
        "unknown",
        "citations",
        "invalid_citations",
        "answer_contains_fact",
        "citation_supports_answer",
    }
    out = next(q for q in report["questions"] if q["out_of_scope"])
    assert out["retrieval"]["rank"] is None
    assert out["generation"]["unknown_correct"] is True

    printed = capsys.readouterr().out
    assert "recall@3" in printed and "MRR" in printed and "Geração" in printed
    assert "citação sustenta a resposta" in printed
    assert f"Relatório salvo em {(tmp_path / 'reports' / 'eval.json').as_posix()}" in printed


def test_metrics_are_consistent_with_per_question_results(tmp_path: Path) -> None:
    _, report = run(tmp_path, llm=OracleLLM(ITEMS))
    in_scope = [q for q in report["questions"] if not q["out_of_scope"]]
    ranks = [q["retrieval"]["rank"] for q in in_scope]

    assert report["retrieval"]["recall@1"] == recall_at_k(ranks, 1)
    assert report["retrieval"]["recall@3"] == recall_at_k(ranks, 3)
    for q in in_scope:
        rank = q["retrieval"]["rank"]
        has_fact = [c["has_key_fact"] for c in q["retrieval"]["top_k"]]
        assert (rank is not None and rank <= 3) == any(
            flag and c["document_id"] == q["expected_document"]
            for flag, c in zip(has_fact, q["retrieval"]["top_k"], strict=True)
        )

    generation = report["generation"]
    # O oráculo sempre escreve o fato e cita a fonte que o contém, se ela estiver no top 3.
    assert generation["answer_contains_fact"] == 1.0
    assert generation["false_unknown_rate"] == 0.0
    assert generation["unknown_accuracy"] == 1.0
    assert generation["invalid_citation_rate"] == 0.0
    supported = [q["generation"]["citation_supports_answer"] for q in in_scope]
    assert generation["citation_supports_answer"] == sum(supported) / len(supported)
    for q in in_scope:
        in_top_k = any(c["has_key_fact"] for c in q["retrieval"]["top_k"])
        assert q["generation"]["citation_supports_answer"] == in_top_k


def test_unknown_everywhere_is_right_out_of_scope_and_wrong_in_scope(tmp_path: Path) -> None:
    _, report = run(tmp_path, llm=FakeLLM(reply=UNKNOWN_ANSWER))

    generation = report["generation"]
    assert generation["unknown_accuracy"] == 1.0
    assert generation["false_unknown_rate"] == 1.0
    assert generation["answer_contains_fact"] == 0.0
    assert generation["citation_supports_answer"] == 0.0


def test_never_unknown_fails_out_of_scope(tmp_path: Path, capsys) -> None:
    _, report = run(tmp_path, llm=FakeLLM(reply="Abre às 12h [1]. Veja [9]."))

    generation = report["generation"]
    assert generation["unknown_accuracy"] == 0.0
    assert generation["false_unknown_rate"] == 0.0
    assert generation["invalid_citation_rate"] == 1.0
    horario = next(q for q in report["questions"] if q["id"] == "horario-domingo")
    assert horario["generation"]["answer_contains_fact"] is True
    assert horario["generation"]["invalid_citations"] == [9]


def test_no_llm_evaluates_only_retrieval(tmp_path: Path, capsys) -> None:
    code, report = run(tmp_path, "--no-llm", llm=BrokenLLM())

    assert code == 0
    assert report["generation"] is None
    assert report["config"]["llm_model"] is None
    assert all(q["generation"] is None for q in report["questions"])
    printed = capsys.readouterr().out
    assert "LLM: desligado (--no-llm)" in printed
    assert "Geração" not in printed


def test_top_k_changes_sources_but_not_recall(tmp_path: Path) -> None:
    _, k3 = run(tmp_path, "--no-llm")
    _, k1 = run(tmp_path, "--no-llm", "--top-k", "1")

    assert all(len(q["retrieval"]["top_k"]) == 1 for q in k1["questions"])
    assert k1["retrieval"] == k3["retrieval"]


def test_chunk_size_reindexes_in_temp_dir_without_touching_main_index(
    tmp_path: Path, capsys
) -> None:
    index_dir = tmp_path / ".index"
    assert index.main([str(SAMPLE_DIR), "--index-dir", str(index_dir)], FakeEmbedder()) == 0
    before = {p.name: p.read_bytes() for p in index_dir.iterdir()}

    code, report = run(tmp_path, "--no-llm", "--chunk-size", "500", "--overlap", "100")

    assert code == 0
    assert report["config"]["chunk_size"] == 500
    assert report["config"]["chunks"] > 7
    assert {p.name: p.read_bytes() for p in index_dir.iterdir()} == before


def test_llm_unavailable_suggests_no_llm(tmp_path: Path, capsys) -> None:
    code, report = run(tmp_path, llm=BrokenLLM())

    assert code == 1
    assert report is None
    err = capsys.readouterr().err
    assert "LLM indisponível: Não foi possível conectar ao Ollama." in err
    assert "--no-llm" in err
    assert "Traceback" not in err


def test_inconsistent_dataset_is_rejected(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "q.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "x",
                "question": "P?",
                "expected_document": "horario-e-contato.txt",
                "key_fact": "23h",
            }
        ),
        encoding="utf-8",
    )

    code = evaluate.main(
        [
            "--docs",
            str(SAMPLE_DIR),
            "--dataset",
            str(dataset),
            "--no-llm",
            "--output",
            str(tmp_path / "r.json"),
        ],
        embedder=FakeEmbedder(),
    )

    assert code == 1
    assert "x: '23h' não aparece em 'horario-e-contato.txt'" in capsys.readouterr().err


def test_invalid_top_k(tmp_path: Path, capsys) -> None:
    code, _ = run(tmp_path, "--no-llm", "--top-k", "0")

    assert code == 1
    assert "--top-k" in capsys.readouterr().err


def test_evaluate_question_rank_uses_full_ranking(fake_embedder: FakeEmbedder) -> None:
    store = evaluate.build_eval_index(SAMPLE_DIR, 800, 150, fake_embedder, Path("nao-existe"))
    retriever = Retriever(store, fake_embedder)
    item = EvalItem("x", "chat no site", "horario-e-contato.txt", "22h")

    result = evaluate.evaluate_question(item, retriever, None, top_k=1)

    assert len(result["retrieval"]["top_k"]) == 1
    assert result["retrieval"]["rank"] is not None


class BrokenEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise OSError("sem rede")


def test_embedding_failure_is_a_friendly_message(tmp_path: Path, capsys) -> None:
    code, report = run(tmp_path, "--no-llm", embedder=BrokenEmbedder())

    assert code == 1
    assert report is None
    err = capsys.readouterr().err
    assert "modelo de embeddings indisponível ('fake-bow'): sem rede" in err
    assert "Traceback" not in err


# --- Piso mínimo (portão de qualidade usado no CI) ---------------------------


def _report(ranks: list[int | None]) -> dict:
    questions = [
        {"id": f"q{i}", "out_of_scope": False, "retrieval": {"rank": rank}}
        for i, rank in enumerate(ranks)
    ]
    questions.append({"id": "fora", "out_of_scope": True, "retrieval": {"rank": None}})
    return {
        "retrieval": {
            "questions": len(ranks),
            "recall@3": recall_at_k(ranks, 3),
            "mrr": mean_reciprocal_rank(ranks),
        },
        "questions": questions,
    }


def test_check_floors_passes_above_and_at_the_floor() -> None:
    report = _report([1, 2, 3, 1])  # recall@3 = 1.0, MRR = (1 + 0.5 + 1/3 + 1) / 4 ≈ 0.708

    assert evaluate.check_floors(report, min_recall_at_3=0.9, min_mrr=0.6) == []
    assert evaluate.check_floors(report, min_recall_at_3=1.0) == []  # piso inclusivo
    assert evaluate.check_floors(report) == []  # sem piso, nada a conferir


def test_check_floors_reports_each_metric_below_the_floor() -> None:
    report = _report([1, 4, None, 1])  # recall@3 = 0.5, MRR = (1 + 0.25 + 0 + 1) / 4 = 0.5625

    failures = evaluate.check_floors(report, min_recall_at_3=0.9, min_mrr=0.6)

    assert failures == [
        "recall@3 = 50.0%  (2/4) está abaixo do piso de 90.0%. Fora do top 3: q1, q2",
        "MRR = 0.562 está abaixo do piso de 0.600",
    ]


def test_check_floors_only_checks_the_given_floor() -> None:
    report = _report([1, 4, None, 1])

    assert evaluate.check_floors(report, min_mrr=0.5) == []
    assert len(evaluate.check_floors(report, min_recall_at_3=0.9)) == 1


def test_cli_passes_when_metrics_reach_the_floor(tmp_path: Path, capsys) -> None:
    _, baseline = run(tmp_path, "--no-llm")
    recall3 = baseline["retrieval"]["recall@3"]
    mrr = baseline["retrieval"]["mrr"]

    code, report = run(
        tmp_path, "--no-llm", "--min-recall-at-3", str(recall3), "--min-mrr", str(mrr)
    )

    assert code == 0
    assert report["retrieval"] == baseline["retrieval"]
    out = capsys.readouterr()
    assert "OK: pisos mínimos atendidos" in out.out
    assert "FALHOU" not in out.err


def test_cli_fails_with_message_and_exit_code_below_the_floor(tmp_path: Path, capsys) -> None:
    # Com o embedder falso, "devolucao-site" fica fora do top 3 (recall@3 = 10/11).
    _, baseline = run(tmp_path, "--no-llm")
    assert baseline["retrieval"]["recall@3"] < 1.0
    capsys.readouterr()

    code, report = run(tmp_path, "--no-llm", "--min-recall-at-3", "1", "--min-mrr", "0.99")

    assert code == evaluate.EXIT_BELOW_FLOOR != 0
    assert report is not None  # o relatório é salvo mesmo falhando (vira artefato no CI)
    err = capsys.readouterr().err
    assert "FALHOU: qualidade da recuperação abaixo do piso mínimo." in err
    assert "recall@3 = 90.9%  (10/11) está abaixo do piso de 100.0%" in err
    assert "Fora do top 3: devolucao-site" in err
    assert "MRR = " in err and "está abaixo do piso de 0.990" in err
    assert "eval.json" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("value", ["1.5", "-0.1", "noventa"])
def test_cli_rejects_invalid_floor(tmp_path: Path, capsys, value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, "--no-llm", "--min-recall-at-3", value)

    assert exc.value.code != 0
    assert "esperava um número entre 0 e 1" in capsys.readouterr().err
