"""Command-line interface: ask / ingest / eval / datasets / train / serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answer import answer_question, env_llm_config
from .evaluate import load_questions, run_evaluation
from .ingest import ingest_many, load_many
from .model import DEFAULT_MODEL_PATH, MODEL_NAME, default_model
from .retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data" / "corpus"
DEFAULT_DATASETS = ROOT / "data" / "datasets"
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "questions.json"


def _sources(args: argparse.Namespace) -> list[tuple[str, str]]:
    sources = [(args.corpus, "corpus")]
    datasets = getattr(args, "datasets", None)
    if datasets:
        sources.append((datasets, "dataset"))
    return sources


def _build_retriever(args: argparse.Namespace) -> HybridRetriever:
    chunks = ingest_many(_sources(args))
    if not chunks:
        raise SystemExit(f"No chunks produced from corpus: {args.corpus}")
    return HybridRetriever(chunks)


def _cmd_ask(args: argparse.Namespace) -> int:
    retriever = _build_retriever(args)
    answer = answer_question(
        retriever, args.question, top_k=args.top_k,
        use_llm=not args.no_llm, source=args.source,
    )
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(answer.text)
        print(
            f"\n[confidence: {answer.confidence:.2f} | mode: {answer.mode} | "
            f"abstained: {str(answer.abstained).lower()}]"
        )
    return 0


def _source_stats(args: argparse.Namespace) -> list[dict]:
    documents = load_many(_sources(args))
    chunks = ingest_many(_sources(args))
    stats: dict[str, dict] = {}
    for document in documents:
        entry = stats.setdefault(
            document.source,
            {"source": document.source,
             "kind": document.metadata.get("kind", "corpus"),
             "documents": 0, "chunks": 0},
        )
        entry["documents"] += 1
    for chunk in chunks:
        stats.setdefault(
            chunk.source,
            {"source": chunk.source,
             "kind": chunk.metadata.get("kind", "corpus"),
             "documents": 0, "chunks": 0},
        )["chunks"] += 1
    return [stats[source] for source in sorted(stats)]


def _cmd_ingest(args: argparse.Namespace) -> int:
    stats = _source_stats(args)
    total_docs = sum(e["documents"] for e in stats)
    total_chunks = sum(e["chunks"] for e in stats)
    if args.json:
        print(json.dumps(
            {"documents": total_docs, "chunks": total_chunks, "sources": stats},
            indent=2,
        ))
    else:
        print(f"Corpus: {args.corpus}  Datasets: {args.datasets}")
        print(f"Documents/records: {total_docs}  Chunks: {total_chunks}")
        for entry in stats:
            print(f"  {entry['source']:<32} {entry['kind']:<8} "
                  f"{entry['documents']} doc(s), {entry['chunks']} chunk(s)")
    return 0


def _cmd_datasets(args: argparse.Namespace) -> int:
    stats = _source_stats(args)
    if args.json:
        print(json.dumps({"sources": stats}, indent=2))
    else:
        print(f"{'Source':<34} {'Kind':<9} {'Records':>8} {'Chunks':>7}")
        print("-" * 62)
        for entry in stats:
            print(f"{entry['source']:<34} {entry['kind']:<9} "
                  f"{entry['documents']:>8} {entry['chunks']:>7}")
        print("-" * 62)
        print(f"{'TOTAL':<34} {'':<9} "
              f"{sum(e['documents'] for e in stats):>8} "
              f"{sum(e['chunks'] for e in stats):>7}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    retriever = _build_retriever(args)
    questions = load_questions(args.questions)
    report = run_evaluation(retriever, questions, top_k=args.top_k)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_table())
    return 0


def _cmd_serve_info(args: argparse.Namespace) -> int:
    llm_configured = env_llm_config() is not None
    stats = _source_stats(args)
    info = {
        "name": "WiseNtry AI",
        "model": MODEL_NAME,
        "model_artefact": (
            f"v{default_model().version} "
            f"(threshold {default_model().abstention_threshold})"
            if default_model() else "not loaded (built-in defaults)"
        ),
        "corpus": str(args.corpus),
        "datasets": str(args.datasets),
        "sources": len(stats),
        "documents": sum(e["documents"] for e in stats),
        "chunks": sum(e["chunks"] for e in stats),
        "retrieval": "BM25 + TF-IDF, RRF, heading/phrase/definition boosts, fuzzy typo matching",
        "languages": ["en", "de"],
        "llm_mode": "configured" if llm_configured else "extractive (offline)",
        "web_ui": "python -m rag serve --port 8000",
        "optional_ui": "streamlit run streamlit_app.py  (see requirements-optional.txt)",
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key}: {value}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    artefact = train(
        args.corpus, args.datasets or None, args.questions,
        output_path=args.output or None,
    )
    counts = artefact["training_counts"]
    calibration = counts["calibration"]
    if args.json:
        print(json.dumps({
            "model": artefact["model"],
            "version": artefact["version"],
            "output": str(args.output or DEFAULT_MODEL_PATH),
            "abstention_threshold": artefact["abstention_threshold"],
            "term_weights": len(artefact["term_weights"]),
            "expansions": len(artefact["expansions"]),
            "training_counts": counts,
        }, indent=2))
    else:
        print(f"Trained {artefact['model']} v{artefact['version']} "
              f"-> {args.output or DEFAULT_MODEL_PATH}")
        print("  (learned retrieval weights + abstention calibration; "
              "not a neural language model — see rag/train.py)")
        print(f"  chunks={counts['chunks']} sources={counts['sources']} "
              f"qa_pairs={counts['qa_pairs']} "
              f"(jsonl={counts['jsonl_qa_pairs']}, squad={counts['squad_qa_pairs']})")
        print(f"  term_weights={len(artefact['term_weights'])} "
              f"expansions={len(artefact['expansions'])}")
        print(f"  abstention_threshold={artefact['abstention_threshold']} "
              f"({calibration['method']}; "
              f"answerable={calibration['answerable']}, "
              f"unanswerable={calibration['unanswerable']}, "
              f"false_abstentions={calibration['false_abstentions_at_threshold']}, "
              f"abstention_accuracy={calibration['abstention_accuracy_at_threshold']})")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .web import serve

    serve(args.corpus, args.datasets, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description=(
            "WiseNtry AI — hybrid BM25 + TF-IDF "
            "retrieval with citations and abstention. Runs fully offline; "
            "set NVIDIA_API_KEY (or OPENAI_API_KEY) in the server "
            "environment for optional LLM generation."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--corpus", default=str(DEFAULT_CORPUS),
                       help="corpus directory (default: data/corpus)")
        p.add_argument("--datasets", default=str(DEFAULT_DATASETS),
                       help="datasets directory (default: data/datasets; "
                            "pass an empty string to disable)")
        p.add_argument("--json", action="store_true", help="JSON output")

    ask = sub.add_parser("ask", help="ask a question (English or German)")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--source", default=None,
                     help="restrict retrieval to one source file, "
                          "e.g. german_work_vocab.csv")
    ask.add_argument("--no-llm", action="store_true",
                     help="force extractive answering even if a key is set")
    common(ask)
    ask.set_defaults(func=_cmd_ask)

    ingest_parser = sub.add_parser("ingest", help="show corpus/chunk statistics")
    common(ingest_parser)
    ingest_parser.set_defaults(func=_cmd_ingest)

    eval_parser = sub.add_parser("eval", help="run the retrieval evaluation")
    eval_parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    eval_parser.add_argument("--top-k", type=int, default=5)
    common(eval_parser)
    eval_parser.set_defaults(func=_cmd_eval)

    datasets = sub.add_parser(
        "datasets", help="list corpus + dataset sources with counts"
    )
    common(datasets)
    datasets.set_defaults(func=_cmd_datasets)

    serve_info = sub.add_parser("serve-info", help="show runtime configuration")
    common(serve_info)
    serve_info.set_defaults(func=_cmd_serve_info)

    train_parser = sub.add_parser(
        "train",
        help="train WiseNtry-1B (learned retrieval weights + "
             "abstention calibration) and write data/model/knov-1b.json",
    )
    train_parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    train_parser.add_argument("--output", default=None,
                              help="artefact path (default: data/model/knov-1b.json)")
    common(train_parser)
    train_parser.set_defaults(func=_cmd_train)

    serve = sub.add_parser("serve", help="start the web UI + JSON API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    common(serve)
    serve.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
