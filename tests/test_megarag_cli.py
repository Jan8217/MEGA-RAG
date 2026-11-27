import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from healthquestdb import evaluate_predictions, load_dataset
from healthquestdb.megarag import Settings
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
        self.checkpoint = self.output.with_name("predictions.json.checkpoint.sqlite3")
        self.provenance = self.output.with_name("predictions.json.run.json")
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

    def test_interrupted_run_resumes_and_records_exact_output_hash(self):
        previous = b'{"previous": "output"}\n'
        self.output.write_bytes(previous)
        self.provenance.write_bytes(previous)
        settings = Settings(
            llm_model="offline-model",
            openai_api_key="fixture-api-credential",
            openai_base_url="https://fixture-user:fixture-password@example.test/v1?token=fixture-query",
        )

        def interrupt(question):
            if question == BATCH["302"]["QUESTION"]:
                raise KeyboardInterrupt()
            return RESPONSES[question]

        with self.assertRaises(KeyboardInterrupt):
            run_predictions(
                self.dataset, self.output, mode="llm_only", batch=0,
                answer_question=interrupt, settings=settings,
            )
        self.assertTrue(self.checkpoint.is_file())
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual(self.provenance.read_bytes(), previous)
        with self.assertRaisesRegex(ValueError, "Use --resume"):
            run_predictions(self.dataset, self.output, mode="llm_only", batch=0, settings=settings)

        seen = []

        def answer(question):
            seen.append(question)
            return RESPONSES[question]

        rotated_key = replace(settings, openai_api_key="fixture-other-credential")
        report = run_predictions(
            self.dataset, self.output, mode="llm_only", batch=0,
            answer_question=answer, settings=rotated_key, resume=True,
        )
        self.assertEqual(seen, [BATCH["302"]["QUESTION"]])
        self.assertEqual((report["resumed_records"], report["generated_records"]), (1, 1))
        self.assertEqual(list(json.loads(self.output.read_bytes())), ["301", "302"])
        metadata = json.loads(self.provenance.read_bytes())
        self.assertEqual(metadata["predictions_sha256"], sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(metadata["dataset_sha256"], sha256(self.dataset.read_bytes()).hexdigest())
        self.assertEqual(metadata["selection"]["records"], 2)
        self.assertEqual(metadata["settings"]["llm_model"], "offline-model")
        self.assertIn("python", metadata["runtime_versions"])
        self.assertNotIn("faiss-cpu", metadata["runtime_versions"])
        for path in (self.checkpoint, self.provenance):
            self.assertNotIn(b"fixture-", path.read_bytes())

        with patch("healthquestdb.runner.create_answerer") as make_answerer:
            report = run_predictions(
                self.dataset, self.output, mode="llm_only", batch=0, settings=rotated_key, resume=True,
            )
        make_answerer.assert_not_called()
        self.assertEqual(report["generated_records"], 0)

    def test_resume_rejects_changed_index_settings_selection_and_dataset_bytes(self):
        settings = Settings(llm_model="offline-model", seed=17)
        index = {"embedding_model": settings.embedding_model, "manifest_sha256": "manifest-a"}
        with patch("healthquestdb.runner.index_identity", return_value=index) as identity:
            run_predictions(
                self.dataset, self.output, mode="mega_rag", batch=0,
                answer_question=RESPONSES.__getitem__, settings=settings,
            )
            config = {"mode": "mega_rag", "batch": 0, "settings": settings, "resume": True}
            invalid_overrides = (
                {"settings": replace(settings, seed=18)},
                {"settings": replace(settings, threshold=0.7)},
                {"limit": 1},
                {"batch": 1},
                {"mode": "llm_only"},
            )
            for overrides in invalid_overrides:
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "fingerprint"):
                    run_predictions(self.dataset, self.output, **(config | overrides))

            identity.return_value = index | {"manifest_sha256": "manifest-b"}
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                run_predictions(self.dataset, self.output, **config)
            identity.return_value = index

            with ZipFile(self.dataset, "a") as archive:
                archive.comment = b"Different archive bytes, same selected questions."
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                run_predictions(self.dataset, self.output, **config)

    def test_concurrent_run_fails_without_invoking_second_generator(self):
        settings = Settings(llm_model="offline-model")

        def answer(question):
            with patch("healthquestdb.runner.create_answerer") as make_answerer:
                with self.assertRaisesRegex(RuntimeError, "checkpoint is in use"):
                    run_predictions(
                        self.dataset, self.output, mode="llm_only", batch=0, settings=settings,
                        resume=True,
                    )
                make_answerer.assert_not_called()
            return RESPONSES[question]

        run_predictions(
            self.dataset, self.output, mode="llm_only", batch=0, settings=settings,
            answer_question=answer,
        )

    def test_publish_failure_preserves_output_and_completed_checkpoint(self):
        last_output = b'{"previous": "output"}\n'
        self.output.write_bytes(last_output)
        self.provenance.mkdir()
        settings = Settings(llm_model="offline-model")
        with self.assertRaises(OSError):
            run_predictions(
                self.dataset, self.output, mode="llm_only", batch=0, settings=settings,
                answer_question=RESPONSES.__getitem__,
            )
        self.assertEqual(self.output.read_bytes(), last_output)

        self.provenance.rmdir()
        with patch("healthquestdb.runner.create_answerer") as make_answerer:
            run_predictions(self.dataset, self.output, mode="llm_only", batch=0, settings=settings, resume=True)
        make_answerer.assert_not_called()
        self.assertEqual(list(json.loads(self.output.read_bytes())), ["301", "302"])

    def test_cli_dry_run_honors_batch_and_limit_without_writing_output(self):
        environment = os.environ.copy()
        for name in ("OPENAI_API_KEY", "MEGARAG_LLM_MODEL"):
            environment.pop(name, None)
        command = [
            sys.executable, "-B", "-m", "healthquestdb", "run", "--mode", "mega_rag",
            "--dataset", str(self.dataset), "--output", str(self.output),
            "--batch", "0", "--limit", "1", "--dry-run", "--resume",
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
        self.assertFalse(self.checkpoint.exists())
        self.assertFalse(self.provenance.exists())
