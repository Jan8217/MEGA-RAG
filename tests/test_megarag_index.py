import json
import sys
import unittest
from dataclasses import replace
from enum import Enum
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from healthquestdb.megarag import (
    Settings, _load_index, _mega_answerer, _sentence_chunks, build_index, index_identity,
)


class ByteEncoding:
    def encode(self, text, *, disallowed_special):
        return list(text.encode("utf-8"))

    def decode(self, tokens, *, errors):
        return bytes(tokens).decode("utf-8", errors=errors)


class DistanceStrategy(str, Enum):
    EUCLIDEAN_DISTANCE = "EUCLIDEAN_DISTANCE"


class IndexFlatL2:
    pass


class ChunkingTests(unittest.TestCase):
    def test_oversized_sentence_preserves_unicode_and_respects_token_limit(self):
        sentence = "a" * 1023 + "词语" + "b" * 1019 + "🙂"
        with patch.dict(sys.modules, {"nltk.tokenize": SimpleNamespace(sent_tokenize=lambda text: [text])}):
            chunks = list(_sentence_chunks(sentence, ByteEncoding()))

        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), sentence)
        self.assertTrue(all(len(chunk.encode("utf-8")) <= 1024 for chunk in chunks))

    def test_spaces_between_sentences_are_included_in_token_limit(self):
        tokenizer = SimpleNamespace(sent_tokenize=lambda text: text.split())
        with patch.dict(sys.modules, {"nltk.tokenize": tokenizer}):
            self.assertEqual(list(_sentence_chunks("ab cd", ByteEncoding(), max_tokens=4)), ["ab", "cd"])


class IndexManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.settings = Settings(
            corpus_dir=root / "evidence", index_dir=root / "index", openai_api_key="fake-test-key",
        )
        self.settings.corpus_dir.mkdir()
        self.evidence_bytes = b'["The evidence is independently curated."]'
        (self.settings.corpus_dir / "evidence.json").write_bytes(self.evidence_bytes)
        self.manifest = self.settings.index_dir / "manifest.json"
        self.faiss = Mock()
        self.embedding_factory = Mock()
        modules = {
            "tiktoken": SimpleNamespace(get_encoding=lambda model: ByteEncoding()),
            "nltk.tokenize": SimpleNamespace(sent_tokenize=lambda text: [text]),
            "langchain_community.vectorstores": SimpleNamespace(FAISS=self.faiss),
            "langchain_community.vectorstores.utils": SimpleNamespace(DistanceStrategy=DistanceStrategy),
            "langchain_core.documents": SimpleNamespace(Document=SimpleNamespace),
            "langchain_huggingface": SimpleNamespace(HuggingFaceEmbeddings=self.embedding_factory),
        }
        for patcher in (
            patch.dict(sys.modules, modules),
            patch("healthquestdb.megarag._index_dependency_versions", return_value={"faiss-cpu": "1.9"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        vectorstore = self.faiss.from_documents.return_value
        vectorstore.index = IndexFlatL2()
        vectorstore.distance_strategy = DistanceStrategy.EUCLIDEAN_DISTANCE
        vectorstore._normalize_L2 = False
        vectorstore.save_local.side_effect = self._save_artifacts

    @staticmethod
    def _save_artifacts(directory):
        path = Path(directory)
        path.mkdir(exist_ok=True)
        (path / "index.faiss").write_bytes(b"vector index fixture")
        (path / "index.pkl").write_bytes(b"document store fixture")

    def test_build_records_evidence_artifacts_and_safe_configuration(self):
        self.assertEqual(build_index(self.settings), 1)
        manifest = json.loads(self.manifest.read_bytes())
        identity = index_identity(self.settings)

        self.assertEqual(manifest["embedding_model"], self.settings.embedding_model)
        self.assertEqual(manifest["chunking"]["max_tokens"], 1024)
        self.assertEqual(manifest["index"], {
            "type": "IndexFlatL2", "distance_strategy": "EUCLIDEAN_DISTANCE", "normalize_l2": False,
        })
        self.assertEqual(manifest["evidence"], [{
            "file": "evidence.json",
            "size_bytes": len(self.evidence_bytes),
            "sha256": sha256(self.evidence_bytes).hexdigest(),
        }])
        self.assertEqual(set(manifest["artifacts"]), {"index.faiss", "index.pkl"})
        self.assertEqual(manifest["dependency_versions"], {"faiss-cpu": "1.9"})
        self.assertEqual(identity["artifacts"], manifest["artifacts"])
        self.assertEqual(identity["manifest_sha256"], sha256(self.manifest.read_bytes()).hexdigest())
        self.assertNotIn(self.settings.openai_api_key, self.manifest.read_text(encoding="utf-8"))

        _load_index(replace(self.settings, allow_index_load=True))
        self.assertEqual(self.faiss.load_local.call_args.kwargs, {
            "allow_dangerous_deserialization": True,
            "distance_strategy": DistanceStrategy.EUCLIDEAN_DISTANCE,
            "normalize_L2": False,
        })

    def test_manifest_uses_path_fingerprint_for_local_embedding_model(self):
        local_model = self.settings.index_dir.parent / "local-model-directory"
        local_model.mkdir()
        local_settings = replace(self.settings, embedding_model=str(local_model))
        build_index(local_settings)
        manifest = json.loads(self.manifest.read_bytes())
        self.assertTrue(manifest["embedding_model"].startswith("local-path-sha256:"))
        self.assertEqual(index_identity(local_settings)["embedding_model"], manifest["embedding_model"])
        self.assertNotIn(local_model.name, self.manifest.read_text(encoding="utf-8"))

    def test_modern_index_checks_model_and_bytes_before_deserialization(self):
        build_index(self.settings)
        trusted = replace(self.settings, allow_index_load=True)

        with self.assertRaisesRegex(ValueError, "embedding model differs"):
            _load_index(replace(trusted, embedding_model="a/different-model"))
        with (self.settings.index_dir / "index.pkl").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact integrity check failed"):
            _load_index(trusted)
        self.faiss.load_local.assert_not_called()

    def test_manifest_with_unrecognized_chunk_configuration_is_rejected(self):
        build_index(self.settings)
        content = json.loads(self.manifest.read_bytes())
        content["chunking"]["max_tokens"] = 100
        self.manifest.write_text(json.dumps(content), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported index configuration"):
            index_identity(self.settings)

        content["chunking"]["max_tokens"] = 1024
        content["index"]["normalize_l2"] = True
        self.manifest.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported index configuration"):
            index_identity(self.settings)

    def test_legacy_index_can_be_identified_but_still_requires_explicit_trust(self):
        self._save_artifacts(self.settings.index_dir)
        identity = index_identity(self.settings)
        self.assertIsNone(identity["manifest_sha256"])
        self.assertEqual(identity["artifacts"]["index.faiss"]["sha256"], sha256(b"vector index fixture").hexdigest())
        with self.assertRaisesRegex(ValueError, "index you trust"):
            _load_index(self.settings)
        self.faiss.load_local.assert_not_called()

        _load_index(replace(self.settings, allow_index_load=True))
        self.faiss.load_local.assert_called_once()

    def test_index_directory_is_not_published_when_staged_artifacts_are_incomplete(self):
        def save_incomplete(directory):
            Path(directory).mkdir()

        self.faiss.from_documents.return_value.save_local.side_effect = save_incomplete
        with self.assertRaisesRegex(FileNotFoundError, "Missing index file"):
            build_index(self.settings)
        self.assertFalse(self.settings.index_dir.exists())


class CandidateSamplingTests(unittest.TestCase):
    def test_seeded_questions_sample_the_same_temperatures_after_resume(self):
        document = SimpleNamespace(page_content="Example evidence")
        vectorstore = SimpleNamespace(
            docstore=SimpleNamespace(search=lambda document_id: document),
            index_to_docstore_id={0: "example"},
            similarity_search=lambda question, k: [document],
        )
        settings = Settings(seed=101, sample_k=3)
        sparse = SimpleNamespace(invoke=lambda question: [document])
        reranker = SimpleNamespace(predict=lambda pairs: [1.0])
        modules = {
            "langchain_community.retrievers": SimpleNamespace(
                BM25Retriever=SimpleNamespace(from_documents=lambda documents, k: sparse),
            ),
            "sentence_transformers": SimpleNamespace(
                CrossEncoder=lambda model: reranker, SentenceTransformer=lambda model: None,
            ),
        }

        def temperatures(questions):
            generate = Mock(return_value="Example answer.\nFINAL DECISION: yes")
            answer = _mega_answerer(settings, vectorstore, generate)
            for question in questions:
                answer(question)
            return [call.args[1] for call in generate.call_args_list]

        with (
            patch.dict(sys.modules, modules),
            patch("healthquestdb.megarag._discrepancy_score", return_value=0),
            patch("healthquestdb.megarag._fuse_candidates", side_effect=lambda answers, encoder: answers[0]),
        ):
            complete = temperatures(["First question?", "Second question?"])
            resumed = temperatures(["Second question?"])

        self.assertEqual(complete[settings.sample_k:], resumed)
        self.assertNotEqual(complete[:settings.sample_k], resumed)
