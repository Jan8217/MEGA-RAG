import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from healthquestdb import evaluate_predictions, load_dataset
from healthquestdb.runner import run_predictions


REPO_ROOT = Path(__file__).resolve().parents[1]
BATCH = {
    "301": {
        "QUESTION": "Is a triangle a polygon?",
        "LONG_ANSWER": "A triangle has straight sides and a closed outline.",
        "final_decision": "yes",
    },
    "302": {
        "QUESTION": "Does a triangle have four sides?",
        "LONG_ANSWER": "A triangle has three sides.",
        "final_decision": "no",
    },
}
OTHER_BATCH = {
    "303": {
        "QUESTION": "Is a circle a polygon?",
        "LONG_ANSWER": "A circle has a curved boundary.",
        "final_decision": "no",
    },
}
RESPONSES = {
    BATCH["301"]["QUESTION"]: "It is a closed figure with straight sides.\nFINAL DECISION: yes",
    BATCH["302"]["QUESTION"]: "It has three sides.\nFINAL DECISION: no",
}


class RunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dataset = Path(directory.name) / "benchmark.zip"
        self.output = Path(directory.name) / "predictions.json"
        with ZipFile(self.dataset, "w") as archive:
            archive.writestr("test_batch_0.json", json.dumps(BATCH))
            archive.writestr("test_batch_1.json", json.dumps(OTHER_BATCH))

    def test_runner_output_can_be_scored_by_existing_evaluator(self):
        seen_questions = []

        def answer_question(question):
            seen_questions.append(question)
            return RESPONSES[question]

        run_predictions(
            self.dataset, self.output, mode="mega_rag", batch=0,
            answer_question=answer_question,
        )

        self.assertEqual(seen_questions, [record["QUESTION"] for record in BATCH.values()])
        predictions = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(set(predictions), set(BATCH))
        self.assertEqual(predictions["301"]["FINAL_DECISION"], "yes")
        self.assertEqual(predictions["302"]["FINAL_DECISION"], "no")
        self.assertIn("closed figure with straight sides", predictions["301"]["ANSWER"])
        scores = evaluate_predictions(load_dataset(self.dataset, batch=0), predictions)
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["f1"], 1.0)

    def test_missing_or_conflicting_final_decisions_fail_with_record_id(self):
        responses = (
            "A response without a final decision.",
            "Conflicting output.\nFINAL DECISION: yes\nFINAL DECISION: no",
        )
        for response in responses:
            with self.subTest(response=response):
                with self.assertRaisesRegex(ValueError, "301"):
                    run_predictions(
                        self.dataset, self.output, mode="llm_only", batch=0,
                        answer_question=lambda question: response,
                    )
                self.assertFalse(self.output.exists())

    def test_provider_failure_preserves_existing_output(self):
        previous = b'{"previous": "output"}\n'
        self.output.write_bytes(previous)

        def answer_question(question):
            if question == BATCH["302"]["QUESTION"]:
                raise RuntimeError("simulated provider failure")
            return RESPONSES[question]

        with self.assertRaisesRegex(RuntimeError, "302"):
            run_predictions(
                self.dataset, self.output, mode="dense_rag", batch=0,
                answer_question=answer_question,
            )
        self.assertEqual(self.output.read_bytes(), previous)

    def test_cli_dry_run_honors_batch_and_limit_without_writing_output(self):
        environment = os.environ.copy()
        for name in ("OPENAI_API_KEY", "MEGARAG_LLM_MODEL"):
            environment.pop(name, None)
        command = [
            sys.executable, "-B", "-m", "healthquestdb", "run", "--mode", "mega_rag",
            "--dataset", str(self.dataset), "--output", str(self.output),
            "--batch", "0", "--limit", "1", "--dry-run",
        ]
        result = subprocess.run(
            command, cwd=REPO_ROOT, env=environment, capture_output=True,
            text=True, encoding="utf-8", timeout=15,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["records"], 1)
        self.assertEqual(plan["batch"], 0)
        self.assertEqual(plan["mode"], "mega_rag")
        self.assertEqual(Path(plan["output"]).resolve(), self.output.resolve())
        self.assertIs(plan["dry_run"], True)
        self.assertFalse(self.output.exists())
