import json
import os
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from .dataset import load_dataset
from .megarag import extract_final_decision


def select_questions(
    dataset: str | Path, output: str | Path, *, batch: int | None, limit: int | None
) -> dict[str, str]:
    output = Path(output)
    if output.suffix.lower() != ".json" or output.resolve() == Path(dataset).resolve():
        raise ValueError("choose a separate .json file for predictions")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer")

    records = load_dataset(dataset, batch=batch)
    selected = islice(records.items(), limit)
    return {record_id: record["QUESTION"] for record_id, record in selected}


def save_predictions(
    questions: dict[str, str], output: str | Path, answer_question: Callable[[str], str]
) -> None:
    output = Path(output)
    predictions = {}
    for record_id, question in questions.items():
        try:
            answer = answer_question(question)
        except Exception as exc:
            raise RuntimeError(f"generation failed for record {record_id}: {type(exc).__name__}") from exc
        try:
            decision = extract_final_decision(answer)
        except ValueError as exc:
            raise ValueError(f"prediction for record {record_id}: {exc}") from exc
        predictions[record_id] = {"ANSWER": answer, "FINAL_DECISION": decision}

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(predictions, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_predictions(
    dataset: str | Path,
    output: str | Path,
    *,
    mode: str,
    batch: int | None = None,
    limit: int | None = None,
    answer_question: Callable[[str], str],
) -> dict[str, object]:
    questions = select_questions(dataset, output, batch=batch, limit=limit)
    save_predictions(questions, output, answer_question)
    return {"records": len(questions), "mode": mode, "batch": batch, "output": str(output)}
