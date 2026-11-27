import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from healthquestdb import evaluate_predictions, load_dataset
from healthquestdb.dataset import inspect_dataset, read_json_object


ARCHIVE = Path(__file__).resolve().parents[1] / "test.zip"


def record(decision):
    return {"QUESTION": "Example question", "LONG_ANSWER": "Example answer", "final_decision": decision}


class DatasetTests(unittest.TestCase):
    def test_shipped_archive(self):
        summary = inspect_dataset(ARCHIVE)
        self.assertEqual(summary["records"], 890)
        self.assertEqual(summary["labels"], {"yes": 552, "no": 338})
        self.assertEqual([batch["records"] for batch in summary["batches"]], [99] * 8 + [98])
        self.assertEqual(len(load_dataset(ARCHIVE, batch=8)), 98)

    def test_standalone_batch(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test_batch_0.json"
            path.write_text(json.dumps({"001": record(" YES ")}), encoding="utf-8")
            self.assertEqual(load_dataset(path), {"001": record("yes")})

    def test_duplicate_record_across_archive_members(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("test_batch_0.json", json.dumps({"1": record("yes")}))
                archive.writestr("test_batch_1.json", json.dumps({"1": record("no")}))
            with self.assertRaisesRegex(ValueError, "duplicate record ID"):
                load_dataset(path)

    def test_duplicate_json_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            read_json_object(b'{"1": "no", "1": "yes"}', "predictions.json")


class EvaluationTests(unittest.TestCase):
    def test_scores_yes_as_positive_and_matches_by_id(self):
        records = {
            "1": record("yes"), "2": record("no"), "3": record("no"),
            "4": record("yes"), "5": record("yes"),
        }
        predictions = {
            "5": "no", "4": "no", "3": {"final_decision": "no"},
            "2": "yes", "1": {"FINAL_DECISION": " Yes "},
        }
        scores = evaluate_predictions(records, predictions)
        self.assertEqual(scores["accuracy"], 2 / 5)
        self.assertEqual(scores["precision"], 1 / 2)
        self.assertEqual(scores["recall"], 1 / 3)
        self.assertEqual(scores["f1"], 2 / 5)
        self.assertEqual(scores["confusion_matrix"], {
            "true_positive": 1, "true_negative": 1, "false_positive": 1, "false_negative": 2,
        })

    def test_missing_and_unexpected_ids(self):
        with self.assertRaisesRegex(ValueError, "1 missing, 1 unexpected"):
            evaluate_predictions({"1": record("yes")}, {"2": "no"})

    def test_zero_positive_cases(self):
        scores = evaluate_predictions({"1": record("no")}, {"1": "no"})
        self.assertEqual(scores["accuracy"], 1)
        self.assertEqual([scores[metric] for metric in ("precision", "recall", "f1")], [0, 0, 0])
