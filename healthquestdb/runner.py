import json
import os
import platform
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit

from .dataset import load_dataset
from .megarag import Settings, create_answerer, extract_final_decision, index_identity


_CHECKPOINT_VERSION = 1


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
    predictions = {
        record_id: _predict(record_id, question, answer_question)
        for record_id, question in questions.items()
    }
    _write_atomically(Path(output), _json_bytes(predictions))


def _predict(record_id: str, question: str, answer_question: Callable[[str], str]) -> dict[str, str]:
    try:
        answer = answer_question(question)
    except Exception as exc:
        raise RuntimeError(f"generation failed for record {record_id}: {type(exc).__name__}") from exc
    if not isinstance(answer, str):
        raise ValueError(f"prediction for record {record_id}: expected a text answer")
    try:
        decision = extract_final_decision(answer)
    except ValueError as exc:
        raise ValueError(f"prediction for record {record_id}: {exc}") from exc
    return {"ANSWER": answer, "FINAL_DECISION": decision}


def _json_bytes(value: object, *, sort_keys: bool = False) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n").encode("utf-8")


def _write_atomically(output: Path, payload: bytes) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=output.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _endpoint_digest(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    endpoint = urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))
    return sha256(endpoint.encode("utf-8")).hexdigest()


def _runtime_versions(mode: str) -> dict[str, str | None]:
    names = ["langchain-core", "langchain-openai", "openai"]
    if mode != "llm_only":
        names += [
            "faiss-cpu", "huggingface-hub", "langchain-community", "langchain-huggingface",
            "numpy", "sentence-transformers", "torch", "transformers",
        ]
    if mode == "mega_rag":
        names += ["nltk", "rank-bm25", "requests"]

    installed: dict[str, str | None] = {"python": platform.python_version()}
    for name in names:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return installed


def _run_plan(
    dataset_digest: str, questions: dict[str, str], mode: str,
    batch: int | None, limit: int | None, settings: Settings,
) -> dict[str, object]:
    if mode not in ("mega_rag", "dense_rag", "llm_only"):
        raise ValueError(f"unknown generation mode: {mode}")
    configuration: dict[str, object] = {
        "llm_model": settings.llm_model,
        "provider_endpoint_sha256": _endpoint_digest(settings.openai_base_url),
    }
    index = None
    if mode != "llm_only":
        index = index_identity(settings)
        configuration["embedding_model"] = index["embedding_model"]
    if mode == "mega_rag":
        configuration.update({
            "sample_k": settings.sample_k,
            "threshold": settings.threshold,
            "seed": settings.seed,
            "kg_endpoint_sha256": _endpoint_digest(settings.kg_url),
            "translation_endpoint_sha256": _endpoint_digest(settings.translation_url),
        })
    pipeline_source = Path(__file__).with_name("megarag.py").read_text(encoding="utf-8")
    return {
        "dataset_sha256": dataset_digest,
        "selection": {
            "batch": batch,
            "limit": limit,
            "records": len(questions),
            "ids_sha256": sha256(_json_bytes(list(questions))).hexdigest(),
        },
        "mode": mode,
        "settings": configuration,
        "index": index,
        "runtime_versions": _runtime_versions(mode),
        "pipeline_sha256": sha256(pipeline_source.encode("utf-8")).hexdigest(),
    }


def _initialize_checkpoint(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == _CHECKPOINT_VERSION:
        return
    existing = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchone()
    if version != 0 or existing:
        raise ValueError("unsupported prediction checkpoint format")
    connection.execute(f"PRAGMA user_version = {_CHECKPOINT_VERSION}")
    connection.execute(
        "CREATE TABLE run (id INTEGER PRIMARY KEY CHECK (id = 1), fingerprint TEXT NOT NULL, "
        "started_at TEXT NOT NULL, completed_at TEXT)"
    )
    connection.execute(
        "CREATE TABLE predictions (record_id TEXT PRIMARY KEY, answer TEXT NOT NULL, "
        "decision TEXT NOT NULL CHECK (decision IN ('yes', 'no')))"
    )


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_with_checkpoint(
    questions: dict[str, str], output: Path, checkpoint: Path, provenance: Path,
    plan: dict[str, object], answer_question: Callable[[str], str] | None,
    settings: Settings, mode: str, resume: bool,
) -> int:
    fingerprint = sha256(_json_bytes(plan, sort_keys=True)).hexdigest()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(checkpoint, timeout=0.2)) as connection:
            # Keep the exclusive lock across record commits and final publication.
            connection.execute("PRAGMA locking_mode = EXCLUSIVE")
            connection.execute("PRAGMA journal_mode = DELETE")
            connection.execute("PRAGMA synchronous = FULL")
            with connection:
                connection.execute("BEGIN EXCLUSIVE")
                _initialize_checkpoint(connection)
                run = connection.execute("SELECT fingerprint, started_at, completed_at FROM run").fetchone()
                if run is None:
                    answer_question = answer_question or create_answerer(settings, mode)
                    started_at, completed_at = _timestamp(), None
                    connection.execute(
                        "INSERT INTO run VALUES (1, ?, ?, NULL)", (fingerprint, started_at)
                    )
                else:
                    saved_fingerprint, started_at, completed_at = run
                    if not resume:
                        raise ValueError("a checkpoint exists for this output. Use --resume or a new output path")
                    if saved_fingerprint != fingerprint:
                        raise ValueError(
                            "checkpoint fingerprint differs from this run. Match the dataset, selection, mode, "
                            "settings, and index or use a new output path"
                        )

            predictions = {
                record_id: {"ANSWER": answer, "FINAL_DECISION": decision}
                for record_id, answer, decision in connection.execute(
                    "SELECT record_id, answer, decision FROM predictions"
                )
            }
            resumed_records = len(predictions)
            expected_prefix = set(islice(questions, resumed_records))
            if predictions.keys() != expected_prefix or (completed_at and resumed_records != len(questions)):
                raise ValueError("checkpoint records are inconsistent with the selected questions")
            if resumed_records < len(questions):
                answer_question = answer_question or create_answerer(settings, mode)
                for record_id, question in islice(questions.items(), resumed_records, None):
                    prediction = _predict(record_id, question, answer_question)
                    with connection:
                        connection.execute(
                            "INSERT INTO predictions VALUES (?, ?, ?)",
                            (record_id, prediction["ANSWER"], prediction["FINAL_DECISION"]),
                        )
                    predictions[record_id] = prediction

            payload = _json_bytes({record_id: predictions[record_id] for record_id in questions})
            if completed_at is None:
                completed_at = _timestamp()
                with connection:
                    connection.execute("UPDATE run SET completed_at = ? WHERE id = 1", (completed_at,))
            output_digest = sha256(payload).hexdigest()
            metadata = _json_bytes({
                "format_version": _CHECKPOINT_VERSION,
                "fingerprint_sha256": fingerprint,
                **plan,
                "started_at": started_at,
                "completed_at": completed_at,
                "predictions_sha256": output_digest,
            })
            output_matches = output.exists() and _file_digest(output) == output_digest
            if not provenance.exists() or provenance.read_bytes() != metadata:
                _write_atomically(provenance, metadata)
            if not output_matches:
                _write_atomically(output, payload)
            return resumed_records
    except sqlite3.Error as exc:
        if "locked" in str(exc).lower():
            raise RuntimeError("prediction checkpoint is in use by another run") from exc
        raise RuntimeError("cannot read or write the prediction checkpoint") from exc


def run_predictions(
    dataset: str | Path,
    output: str | Path,
    *,
    mode: str,
    batch: int | None = None,
    limit: int | None = None,
    answer_question: Callable[[str], str] | None = None,
    settings: Settings | None = None,
    resume: bool = False,
) -> dict[str, object]:
    dataset, output = Path(dataset), Path(output)
    dataset_digest = _file_digest(dataset) if settings is not None else None
    questions = select_questions(dataset, output, batch=batch, limit=limit)
    result = {"records": len(questions), "mode": mode, "batch": batch, "output": str(output)}
    if settings is None:
        if resume or answer_question is None:
            raise ValueError("model generation and resuming require run settings")
        save_predictions(questions, output, answer_question)
        return result

    assert dataset_digest is not None
    if _file_digest(dataset) != dataset_digest:
        raise ValueError("dataset changed while selecting questions")
    checkpoint = output.with_name(f"{output.name}.checkpoint.sqlite3")
    provenance = output.with_name(f"{output.name}.run.json")
    destinations = [path.resolve() for path in (output, checkpoint, provenance)]
    if dataset.resolve() in destinations or len(set(destinations)) != len(destinations) or checkpoint.is_symlink():
        raise ValueError("choose a separate output path and companion files for this run")
    plan = _run_plan(dataset_digest, questions, mode, batch, limit, settings)
    resumed_records = _run_with_checkpoint(
        questions, output, checkpoint, provenance, plan, answer_question, settings, mode, resume
    )
    return {
        **result,
        "checkpoint": str(checkpoint),
        "provenance": str(provenance),
        "resumed_records": resumed_records,
        "generated_records": len(questions) - resumed_records,
    }
