import ast
import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from healthquestdb.demo import run_demo


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_original_dataset_checksum(self):
        checksum = hashlib.sha256((ROOT / "test.zip").read_bytes()).hexdigest()
        self.assertEqual(checksum, "3def51eb8d2b5988d0798ca55dd2c82e41cb0888fd231eccbcb9df09d8c37f75")

    def test_notebooks_are_source_only(self):
        notebooks = ROOT / "notebooks"
        active = json.loads((notebooks / "RAG.ipynb").read_text(encoding="utf-8"))
        archive = json.loads((notebooks / "original/RAG.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(archive["cells"]), 49)
        for name, notebook in (("RAG.ipynb", active), ("original/RAG.ipynb", archive)):
            self.assertEqual(notebook["nbformat"], 4)
            for number, cell in enumerate(notebook["cells"], 1):
                if cell["cell_type"] != "code":
                    continue
                with self.subTest(notebook=name, cell=number):
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    if name == "RAG.ipynb":
                        ast.parse("".join(cell["source"]))

    def test_relative_links_in_public_guides(self):
        guides = [ROOT / "README.md", *ROOT.glob("docs/*.md"), ROOT / "notebooks/README.md"]
        for guide in guides:
            content = guide.read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)\s]+)\)", content):
                if link.startswith(("#", "https://", "http://")):
                    continue
                with self.subTest(guide=guide.name, link=link):
                    target = link.partition("#")[0]
                    self.assertTrue((guide.parent / target).exists())

    def test_demo_can_save_and_score_an_offline_example(self):
        with TemporaryDirectory() as temporary:
            result = run_demo(Path(temporary) / "demo")
            self.assertTrue(result["offline_demo"])
            self.assertEqual(result["scores"]["records"], 2)
            self.assertEqual(result["scores"]["accuracy"], 1.0)
            self.assertTrue(Path(result["dataset"]).is_file())
            self.assertTrue(Path(result["predictions"]).is_file())
