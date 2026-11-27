from collections import Counter
from collections.abc import Mapping

from .dataset import Label, Record, normalize_label


def _prediction_label(entry: object, record_id: str) -> Label:
    source = f"prediction for record {record_id}"
    if not isinstance(entry, dict):
        return normalize_label(entry, source)

    decisions = [
        normalize_label(entry[key], source)
        for key in ("final_decision", "FINAL_DECISION")
        if key in entry
    ]
    if not decisions:
        raise ValueError(f"{source}: missing final_decision or FINAL_DECISION")
    if len(set(decisions)) > 1:
        raise ValueError(f"{source}: decision fields disagree")
    return decisions[0]


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_predictions(
    records: Mapping[str, Record], predictions: Mapping[str, object]
) -> dict[str, object]:
    """Score complete binary predictions with 'yes' as the positive class."""
    if not records:
        raise ValueError("expected at least one reference record")
    missing = records.keys() - predictions.keys()
    extra = predictions.keys() - records.keys()
    if missing or extra:
        raise ValueError(
            "prediction IDs must match the selected dataset "
            f"({len(missing)} missing, {len(extra)} unexpected)"
        )

    counts = Counter(
        (record["final_decision"], _prediction_label(predictions[record_id], record_id))
        for record_id, record in records.items()
    )
    true_positive = counts["yes", "yes"]
    true_negative = counts["no", "no"]
    false_positive = counts["no", "yes"]
    false_negative = counts["yes", "no"]
    return {
        "records": len(records),
        "positive_label": "yes",
        "accuracy": (true_positive + true_negative) / len(records),
        "precision": _ratio(true_positive, true_positive + false_positive),
        "recall": _ratio(true_positive, true_positive + false_negative),
        "f1": _ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative),
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
    }
