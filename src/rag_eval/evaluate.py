"""Avaliação do RAG com o dataset de `data/eval/`.

Uso:

    uv run python -m rag_eval.evaluate            # recuperação + geração (precisa do LLM)
    uv run python -m rag_eval.evaluate --no-llm   # só recuperação
    uv run python -m rag_eval.evaluate --no-llm --min-recall-at-3 0.9 --min-mrr 0.6  # CI

O índice é sempre gerado de novo a partir dos documentos, com o `--chunk-size`
e o `--overlap` pedidos, numa pasta temporária: o `.index/` principal só é
lido, como cache de embeddings, e nunca é alterado.

Imprime uma tabela e salva um relatório JSON (padrão: `reports/eval.json`) com
as métricas agregadas e o resultado de cada pergunta.

Com `--min-recall-at-3` e/ou `--min-mrr`, a avaliação vira um "portão" de
qualidade: se alguma métrica de recuperação ficar abaixo do piso, o comando
diz o que falhou e sai com código 3 (o relatório é salvo mesmo assim).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_eval.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_documents
from rag_eval.embeddings import Embedder, EmbeddingError, FastEmbedEmbedder
from rag_eval.eval_dataset import (
    DEFAULT_DATASET,
    DatasetError,
    EvalItem,
    load_dataset,
    validate_against_documents,
)
from rag_eval.generation import answer_question
from rag_eval.index import DEFAULT_INDEX_DIR, load_previous
from rag_eval.ingest import DocumentEncodingError, load_documents
from rag_eval.llm import LLM, LLMUnavailableError, llm_from_env
from rag_eval.metrics import (
    answer_contains_fact,
    citation_supports_answer,
    contains_fact,
    first_relevant_rank,
    mean_reciprocal_rank,
    rate,
    recall_at_k,
)
from rag_eval.retrieval import DEFAULT_TOP_K, Retriever, SearchResult, build_index
from rag_eval.vector_store import VectorStore

DEFAULT_DOCS = Path("data/sample")
DEFAULT_OUTPUT = Path("reports/eval.json")
RECALL_KS = (1, 3)
# Código de saída quando uma métrica fica abaixo do piso (1 = erro de execução).
EXIT_BELOW_FLOOR = 3


def _chunk_ref(result: SearchResult, key_fact: str | None) -> dict[str, Any]:
    return {
        "document_id": result.document_id,
        "start": result.start,
        "end": result.end,
        "score": round(result.score, 4),
        "has_key_fact": None if key_fact is None else contains_fact(result.text, key_fact),
    }


def evaluate_question(
    item: EvalItem, retriever: Retriever, llm: LLM | None, top_k: int
) -> dict[str, Any]:
    """Resultado de uma pergunta: ranking do chunk certo e, com LLM, a resposta avaliada.

    A recuperação ordena todos os chunks do índice, para que `rank` (e o MRR)
    não dependa do `top_k`; o relatório guarda só os `top_k` primeiros.
    """
    ranking = retriever.search(item.question, k=max(len(retriever.store), 1))
    rank = None
    if not item.out_of_scope:
        rank = first_relevant_rank(ranking, item.expected_document, item.key_fact)

    result: dict[str, Any] = {
        "id": item.id,
        "question": item.question,
        "out_of_scope": item.out_of_scope,
        "expected_document": item.expected_document,
        "key_fact": item.key_fact,
        "retrieval": {
            "rank": rank,
            "top_k": [_chunk_ref(r, item.key_fact) for r in ranking[:top_k]],
        },
        "generation": None,
    }
    if llm is None:
        return result

    answer = answer_question(item.question, retriever, llm, k=top_k)
    generation: dict[str, Any] = {
        "answer": answer.answer,
        "unknown": answer.unknown,
        "citations": [
            {
                "n": c.n,
                "document_id": c.document_id,
                "start": c.start,
                "end": c.end,
                "has_key_fact": None
                if item.key_fact is None
                else contains_fact(c.snippet, item.key_fact),
            }
            for c in answer.citations
        ],
        "invalid_citations": answer.invalid_citations,
    }
    if item.out_of_scope:
        generation["unknown_correct"] = answer.unknown
    else:
        generation["answer_contains_fact"] = answer_contains_fact(answer, item.key_fact)
        generation["citation_supports_answer"] = citation_supports_answer(answer, item.key_fact)
    result["generation"] = generation
    return result


def aggregate(questions: Sequence[dict[str, Any]], with_llm: bool) -> dict[str, Any]:
    """Métricas agregadas a partir dos resultados por pergunta."""
    in_scope = [q for q in questions if not q["out_of_scope"]]
    out_of_scope = [q for q in questions if q["out_of_scope"]]
    ranks = [q["retrieval"]["rank"] for q in in_scope]

    retrieval: dict[str, Any] = {"questions": len(in_scope)}
    for k in RECALL_KS:
        retrieval[f"recall@{k}"] = recall_at_k(ranks, k)
    retrieval["mrr"] = mean_reciprocal_rank(ranks)

    generation = None
    if with_llm:
        gen_in = [q["generation"] for q in in_scope]
        gen_out = [q["generation"] for q in out_of_scope]
        generation = {
            "in_scope_questions": len(in_scope),
            "out_of_scope_questions": len(out_of_scope),
            "answer_contains_fact": rate([g["answer_contains_fact"] for g in gen_in]),
            "citation_supports_answer": rate([g["citation_supports_answer"] for g in gen_in]),
            "false_unknown_rate": rate([g["unknown"] for g in gen_in]),
            "unknown_accuracy": rate([g["unknown_correct"] for g in gen_out]),
            "invalid_citation_rate": rate(
                [bool(q["generation"]["invalid_citations"]) for q in questions]
            ),
        }
    return {"retrieval": retrieval, "generation": generation}


def run_evaluation(
    items: Sequence[EvalItem], retriever: Retriever, llm: LLM | None, top_k: int
) -> dict[str, Any]:
    """Avalia todas as perguntas. Devolve `{"retrieval", "generation", "questions"}`.

    Raises:
        LLMUnavailableError: o LLM não respondeu.
        EmbeddingError: o modelo de embeddings falhou.
    """
    questions = [evaluate_question(item, retriever, llm, top_k) for item in items]
    return {**aggregate(questions, with_llm=llm is not None), "questions": questions}


def _pct(value: float, total: int) -> str:
    return f"{value * 100:5.1f}%  ({round(value * total)}/{total})"


def _mark(flag: bool | None) -> str:
    return "-" if flag is None else ("✓" if flag else "✗")


def format_report(report: dict[str, Any]) -> str:
    """Tabela legível com as métricas agregadas e uma linha por pergunta."""
    config = report["config"]
    retrieval = report["retrieval"]
    generation = report["generation"]
    lines = [
        f"Avaliação: {config['questions']} perguntas ({config['in_scope_questions']} no escopo, "
        f"{config['out_of_scope_questions']} fora) | {config['chunks']} chunks "
        f"(chunk_size={config['chunk_size']}, overlap={config['overlap']}) | "
        f"top_k={config['top_k']}",
        f"Embeddings: {config['embedding_model']}",
        f"LLM: {config['llm_model'] or 'desligado (--no-llm)'}",
        "",
        f"Recuperação ({retrieval['questions']} perguntas no escopo)",
    ]
    n = retrieval["questions"]
    for k in RECALL_KS:
        lines.append(f"  {f'recall@{k}':<34}{_pct(retrieval[f'recall@{k}'], n)}")
    lines.append(f"  {'MRR':<34}{retrieval['mrr']:6.3f}")

    if generation is not None:
        n_in = generation["in_scope_questions"]
        n_out = generation["out_of_scope_questions"]
        rows = [
            ("resposta contém o trecho-chave", generation["answer_contains_fact"], n_in),
            ("citação sustenta a resposta", generation["citation_supports_answer"], n_in),
            ('"não sei" indevido (no escopo)', generation["false_unknown_rate"], n_in),
            ('"não sei" certo (fora do escopo)', generation["unknown_accuracy"], n_out),
            ("com citação inválida", generation["invalid_citation_rate"], n_in + n_out),
        ]
        lines += ["", "Geração"]
        lines += [f"  {label:<34}{_pct(value, total)}" for label, value, total in rows]

    width = max(len(q["id"]) for q in report["questions"])
    lines += ["", "Por pergunta", f"  {'id':<{width}}  rank  resposta  citação  não sei"]
    for q in report["questions"]:
        rank = q["retrieval"]["rank"]
        rank_text = "" if q["out_of_scope"] else (str(rank) if rank is not None else "-")
        gen = q["generation"]
        if gen is None:
            answer_mark = citation_mark = unknown_mark = ""
        elif q["out_of_scope"]:
            answer_mark = citation_mark = ""
            unknown_mark = _mark(gen["unknown_correct"])
        else:
            answer_mark = _mark(gen["answer_contains_fact"])
            citation_mark = _mark(gen["citation_supports_answer"])
            unknown_mark = "✗ indevido" if gen["unknown"] else ""
        lines.append(
            f"  {q['id']:<{width}}  {rank_text:>4}  {answer_mark:<8}  {citation_mark:<7}  "
            f"{unknown_mark}".rstrip()
        )
    lines.append("")
    lines.append("rank: posição do 1º chunk do documento esperado com o trecho-chave (- = nenhum).")
    return "\n".join(lines)


def check_floors(
    report: dict[str, Any],
    min_recall_at_3: float | None = None,
    min_mrr: float | None = None,
) -> list[str]:
    """Compara as métricas de recuperação com os pisos. Devolve as falhas (vazio = passou).

    O piso é inclusivo: métrica igual ao piso passa. Um piso `None` não é conferido.
    A mensagem de recall@3 lista as perguntas cujo trecho certo ficou fora do top 3.
    """
    retrieval = report["retrieval"]
    total = retrieval["questions"]
    failures = []
    if min_recall_at_3 is not None and retrieval["recall@3"] < min_recall_at_3:
        missed = [
            q["id"]
            for q in report["questions"]
            if not q["out_of_scope"]
            and (q["retrieval"]["rank"] is None or q["retrieval"]["rank"] > 3)
        ]
        failures.append(
            f"recall@3 = {_pct(retrieval['recall@3'], total).strip()} está abaixo do piso de "
            f"{min_recall_at_3 * 100:.1f}%. Fora do top 3: {', '.join(missed)}"
        )
    if min_mrr is not None and retrieval["mrr"] < min_mrr:
        failures.append(f"MRR = {retrieval['mrr']:.3f} está abaixo do piso de {min_mrr:.3f}")
    return failures


def _fraction(text: str) -> float:
    """Tipo do argparse para os pisos: número entre 0 e 1."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"esperava um número entre 0 e 1, recebi {text!r}"
        ) from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"esperava um número entre 0 e 1, recebi {text!r}")
    return value


def build_eval_index(
    docs: Path, chunk_size: int, overlap: int, embedder: Embedder, cache_dir: Path
) -> VectorStore:
    """Indexa `docs` numa pasta temporária, usando `cache_dir` só para leitura (cache)."""
    chunks = chunk_documents(load_documents(docs), chunk_size=chunk_size, overlap=overlap)
    try:
        store, _ = build_index(chunks, embedder, previous=load_previous(cache_dir))
    except Exception as exc:
        raise EmbeddingError(embedder.model_name, str(exc)) from exc
    with tempfile.TemporaryDirectory(prefix="rag-eval-index-") as tmp:
        store.save(tmp)
        return VectorStore.load(tmp)


def main(
    argv: Sequence[str] | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.evaluate",
        description="Avalia recuperação e geração com o dataset de perguntas.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, help="trechos enviados ao LLM (padrão 3)"
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--no-llm", action="store_true", help="avalia só a recuperação")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="índice usado só como cache de embeddings (não é alterado)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--min-recall-at-3",
        type=_fraction,
        default=None,
        help=f"piso de recall@3 (0 a 1); abaixo dele sai com código {EXIT_BELOW_FLOOR}",
    )
    parser.add_argument(
        "--min-mrr",
        type=_fraction,
        default=None,
        help=f"piso de MRR (0 a 1); abaixo dele sai com código {EXIT_BELOW_FLOOR}",
    )
    args = parser.parse_args(argv)

    if args.top_k <= 0:
        print("Erro: --top-k deve ser maior que zero", file=sys.stderr)
        return 1

    try:
        items = load_dataset(args.dataset)
        problems = validate_against_documents(items, load_documents(args.docs))
        if problems:
            raise DatasetError(
                "dataset inconsistente com os documentos:\n  " + "\n  ".join(problems)
            )
        embedder = embedder or FastEmbedEmbedder()
        store = build_eval_index(
            args.docs, args.chunk_size, args.overlap, embedder, cache_dir=args.index_dir
        )
        if not args.no_llm:
            llm = llm or llm_from_env()
        report_body = run_evaluation(
            items, Retriever(store, embedder), None if args.no_llm else llm, args.top_k
        )
    except (
        FileNotFoundError,
        NotADirectoryError,
        DocumentEncodingError,
        ValueError,
    ) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    except EmbeddingError as exc:
        print(
            f"Erro: modelo de embeddings indisponível ('{exc.model_name}'): {exc}\n"
            "Na primeira execução ele é baixado do Hugging Face (~220 MB); verifique a conexão.",
            file=sys.stderr,
        )
        return 1
    except LLMUnavailableError as exc:
        print(
            f"Erro: LLM indisponível: {exc}\nPara avaliar só a recuperação, use --no-llm.",
            file=sys.stderr,
        )
        return 1

    in_scope = sum(1 for item in items if not item.out_of_scope)
    report = {
        "config": {
            "dataset": args.dataset.as_posix(),
            "docs": args.docs.as_posix(),
            "questions": len(items),
            "in_scope_questions": in_scope,
            "out_of_scope_questions": len(items) - in_scope,
            "chunks": len(store),
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "top_k": args.top_k,
            "embedding_model": embedder.model_name,
            "llm_model": None if args.no_llm else llm.model_name,
        },
        **report_body,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(format_report(report))
    print(f"Relatório salvo em {args.output.as_posix()}")

    if args.min_recall_at_3 is None and args.min_mrr is None:
        return 0
    failures = check_floors(report, args.min_recall_at_3, args.min_mrr)
    if failures:
        print(
            "\nFALHOU: qualidade da recuperação abaixo do piso mínimo.\n  "
            + "\n  ".join(failures)
            + f"\nVeja, por pergunta, o rank e os top-k chunks em {args.output.as_posix()}.",
            file=sys.stderr,
        )
        return EXIT_BELOW_FLOOR
    floors = []
    if args.min_recall_at_3 is not None:
        floors.append(f"recall@3 >= {args.min_recall_at_3 * 100:.1f}%")
    if args.min_mrr is not None:
        floors.append(f"MRR >= {args.min_mrr:.3f}")
    print(f"OK: pisos mínimos atendidos ({', '.join(floors)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
