import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from .dataset import DEFAULT_DATASET, inspect_dataset, load_dataset, read_json_object
from .evaluation import evaluate_predictions
from .megarag import Settings, build_index
from .runner import run_predictions, select_questions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MEGA-RAG and evaluate HealthQuestDB predictions.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="show record and label counts")
    evaluate = commands.add_parser("evaluate", help="score a JSON prediction file")
    build = commands.add_parser("build-index", help="index a separate evidence corpus")
    run = commands.add_parser("run", help="generate benchmark predictions")
    demo = commands.add_parser("demo", help="run the offline example")
    demo.add_argument("--output-dir", type=Path, help="write demo predictions to this directory")
    evaluate.add_argument("predictions", type=Path, help="JSON file keyed by record ID")
    for command in (inspect, evaluate, run):
        command.add_argument(
            "--dataset", type=Path, default=DEFAULT_DATASET,
            help="dataset ZIP or JSON batch (default: test.zip in the current directory)",
        )
        command.add_argument("--batch", type=int, help="select one numbered ZIP batch")
    for command in (build, run):
        command.add_argument("--index-dir", type=Path, help="FAISS index directory")
        command.add_argument("--embedding-model", help="Hugging Face embeddings model ID")
    build.add_argument("--corpus-dir", type=Path, help="directory of evidence PDF or JSON files")
    run.add_argument("--mode", choices=("mega_rag", "dense_rag", "llm_only"), default="mega_rag")
    run.add_argument("--output", required=True, type=Path, help="output JSON path")
    run.add_argument("--limit", type=int, help="maximum number of questions to run")
    run.add_argument("--llm-model", help="chat model ID accepted by your provider")
    run.add_argument("--seed", type=int, help="seed used for candidate temperature sampling")
    run.add_argument("--sample-k", type=int, help="number of generated candidates for MEGA-RAG")
    run.add_argument("--threshold", type=float, help="discrepancy threshold for MEGA-RAG clarification")
    run.add_argument("--allow-index-load", action="store_true", help="permit loading a trusted FAISS index")
    run.add_argument("--dry-run", action="store_true", help="validate and list the run plan without inference")
    run.add_argument("--resume", action="store_true", help="continue using completed records from a matching checkpoint")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_dataset(args.dataset, batch=args.batch)
        elif args.command == "evaluate":
            records = load_dataset(args.dataset, batch=args.batch)
            predictions = read_json_object(args.predictions.read_bytes(), str(args.predictions))
            result = evaluate_predictions(records, predictions)
        elif args.command == "build-index":
            settings = Settings.from_env(**{
                name: getattr(args, name)
                for name in ("corpus_dir", "index_dir", "embedding_model")
                if getattr(args, name) is not None
            })
            result = {"chunks": build_index(settings), "index_dir": str(settings.index_dir)}
        elif args.command == "demo":
            from .demo import run_demo

            result = run_demo(args.output_dir)
        elif args.dry_run:
            questions = select_questions(args.dataset, args.output, batch=args.batch, limit=args.limit)
            result = {
                "records": len(questions), "mode": args.mode, "batch": args.batch,
                "output": str(args.output), "dry_run": True,
            }
        else:
            overrides = {
                name: getattr(args, name)
                for name in ("index_dir", "embedding_model", "llm_model", "seed", "sample_k", "threshold")
                if getattr(args, name) is not None
            }
            settings = Settings.from_env(allow_index_load=args.allow_index_load, **overrides)
            result = run_predictions(
                args.dataset, args.output, mode=args.mode, batch=args.batch, limit=args.limit,
                settings=settings, resume=args.resume,
            )
            result["dry_run"] = False
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted.\n")
    except (OSError, ValueError, RuntimeError, ImportError, BadZipFile) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
