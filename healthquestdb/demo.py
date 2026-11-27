import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import load_dataset, read_json_object
from .evaluation import evaluate_predictions
from .runner import run_predictions


_RECORDS = {
    "1": {
        "QUESTION": "Does a triangle have three sides?",
        "LONG_ANSWER": "A triangle is a polygon with three sides.",
        "final_decision": "yes",
    },
    "2": {
        "QUESTION": "Does a square have three sides?",
        "LONG_ANSWER": "A square has four sides.",
        "final_decision": "no",
    },
}
_RESPONSES = {
    "Does a triangle have three sides?": "A triangle has three sides.\nFINAL DECISION: yes",
    "Does a square have three sides?": "A square has four sides.\nFINAL DECISION: no",
}


def _run(directory: Path) -> dict[str, object]:
    dataset = directory / "demo_dataset.json"
    predictions = directory / "demo_predictions.json"
    dataset.write_text(json.dumps(_RECORDS, indent=2) + "\n", encoding="utf-8")
    run_predictions(dataset, predictions, mode="llm_only", answer_question=_RESPONSES.__getitem__)
    scores = evaluate_predictions(
        load_dataset(dataset), read_json_object(predictions.read_bytes(), str(predictions))
    )
    return {"offline_demo": True, "scores": scores}


def run_demo(output_dir: Path | None = None) -> dict[str, object]:
    """Exercise prediction and scoring with synthetic questions and fixed responses."""
    if output_dir is None:
        with TemporaryDirectory(prefix="megarag-demo-") as temporary:
            return _run(Path(temporary))

    output_dir.mkdir(parents=True, exist_ok=False)
    return _run(output_dir) | {
        "dataset": str(output_dir / "demo_dataset.json"),
        "predictions": str(output_dir / "demo_predictions.json"),
    }
