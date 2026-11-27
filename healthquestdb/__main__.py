import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from .dataset import DEFAULT_DATASET, inspect_dataset, load_dataset, read_json_object
from .evaluation import evaluate_predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and score HealthQuestDB.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="show record and label counts")
    evaluate = commands.add_parser("evaluate", help="score a JSON prediction file")
    evaluate.add_argument("predictions", type=Path, help="JSON file keyed by record ID")
    for command in (inspect, evaluate):
        command.add_argument(
            "--dataset", type=Path, default=DEFAULT_DATASET,
            help="dataset ZIP or JSON batch (default: test.zip in the current directory)",
        )
        command.add_argument("--batch", type=int, help="select one numbered ZIP batch")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_dataset(args.dataset, batch=args.batch)
        else:
            records = load_dataset(args.dataset, batch=args.batch)
            predictions = read_json_object(args.predictions.read_bytes(), str(args.predictions))
            result = evaluate_predictions(records, predictions)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
