import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, TypedDict
from zipfile import ZipFile


Label = Literal["yes", "no"]
DEFAULT_DATASET = Path("test.zip")
BATCH_NAME = re.compile(r"test_batch_([0-9]+)\.json")


class Record(TypedDict):
    QUESTION: str
    LONG_ANSWER: str
    final_decision: Label


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key in JSON object")
        result[key] = value
    return result


def read_json_object(data: bytes, source: str) -> dict[str, object]:
    try:
        value = json.loads(data, object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{source}: expected a JSON object keyed by record ID")
    return value


def normalize_label(value: object, source: str) -> Label:
    if isinstance(value, str):
        label = value.strip().lower()
        if label == "yes":
            return "yes"
        if label == "no":
            return "no"
    raise ValueError(f"{source}: expected a decision of 'yes' or 'no'")


def _dataset_members(path: Path, batch: int | None) -> Iterator[tuple[str, bytes]]:
    if path.suffix.lower() == ".json":
        if batch is not None:
            raise ValueError("--batch requires a ZIP dataset")
        yield path.name, path.read_bytes()
        return

    if path.suffix.lower() != ".zip":
        raise ValueError("dataset must be a ZIP archive or a JSON batch")

    with ZipFile(path) as archive:
        members = []
        for info in archive.infolist():
            match = BATCH_NAME.fullmatch(info.filename)
            if match and (batch is None or int(match[1]) == batch):
                members.append((int(match[1]), info))

        if not members:
            expected = "test_batch_<number>.json" if batch is None else f"test_batch_{batch}.json"
            raise ValueError(f"{path.name}: no {expected} member found")

        batch_numbers: set[int] = set()
        for number, info in sorted(members, key=lambda item: item[0]):
            if number in batch_numbers:
                raise ValueError(f"{path.name}: duplicate batch number {number}")
            batch_numbers.add(number)
            yield info.filename, archive.read(info)


def _validated_batches(
    path: str | Path, batch: int | None
) -> Iterator[tuple[str, dict[str, Record]]]:
    seen: set[str] = set()
    for member, data in _dataset_members(Path(path), batch):
        entries = read_json_object(data, member)
        if not entries:
            raise ValueError(f"{member}: expected at least one record")

        records: dict[str, Record] = {}
        for record_id, entry in entries.items():
            if not record_id or not record_id.isascii() or not record_id.isdecimal():
                raise ValueError(f"{member}: expected decimal string record IDs")
            source = f"{member}, record {record_id}"
            if record_id in seen:
                raise ValueError(f"{source}: duplicate record ID across batches")
            if not isinstance(entry, dict):
                raise ValueError(f"{source}: expected a record object")

            question = entry.get("QUESTION")
            answer = entry.get("LONG_ANSWER")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{source}: QUESTION must be a non-empty string")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{source}: LONG_ANSWER must be a non-empty string")

            records[record_id] = {
                "QUESTION": question,
                "LONG_ANSWER": answer,
                "final_decision": normalize_label(entry.get("final_decision"), source),
            }
            seen.add(record_id)
        yield member, records


def load_dataset(
    path: str | Path = DEFAULT_DATASET, *, batch: int | None = None
) -> dict[str, Record]:
    """Return validated records keyed by ID from a ZIP archive or JSON batch."""
    records: dict[str, Record] = {}
    for _, entries in _validated_batches(path, batch):
        records.update(entries)
    return records


def inspect_dataset(path: str | Path, *, batch: int | None = None) -> dict[str, object]:
    """Summarize the dataset without exposing questions or reference answers."""
    totals: Counter[Label] = Counter()
    batches: list[dict[str, object]] = []
    for name, records in _validated_batches(path, batch):
        counts = Counter(record["final_decision"] for record in records.values())
        totals.update(counts)
        batches.append({
            "file": name,
            "records": len(records),
            "labels": {"yes": counts["yes"], "no": counts["no"]},
        })
    return {
        "records": sum(totals.values()),
        "labels": {"yes": totals["yes"], "no": totals["no"]},
        "batches": batches,
    }
