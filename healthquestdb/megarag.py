"""Configurable research pipeline adapted from the MEGA-RAG experiment notebook."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PureWindowsPath
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from sentence_transformers import SentenceTransformer

_MODES = ("mega_rag", "dense_rag", "llm_only")
_INDEX_FILES = ("index.faiss", "index.pkl")
_INDEX_FORMAT = "langchain-faiss"
_INDEX_SCHEMA_VERSION = 1
_INDEX_CONFIGURATION = {
    "type": "IndexFlatL2", "distance_strategy": "EUCLIDEAN_DISTANCE", "normalize_l2": False,
}
_CHUNKING = {
    "strategy": "nltk-sentences-and-token-windows", "encoding": "cl100k_base", "max_tokens": 1024,
}
_INDEX_DEPENDENCIES = (
    "faiss-cpu", "langchain-community", "langchain-core", "langchain-huggingface",
    "nltk", "numpy", "PyMuPDF", "sentence-transformers", "tiktoken", "torch",
)
_DECISION_LINE = re.compile(
    r"final[ \t]+decision[ \t]*[:：]?[ \t]*(yes|no)[.!]?",
    re.IGNORECASE,
)
_ANSWER_INSTRUCTIONS = (
    "Answer the public-health benchmark question in two or three concise sentences. "
    "When evidence is supplied, base the answer on the relevant evidence. "
    "End with a separate line containing FINAL DECISION: yes or FINAL DECISION: no."
)


@dataclass(frozen=True)
class Settings:
    """Local evidence paths and model settings for a research run."""

    corpus_dir: Path = Path("evidence")
    index_dir: Path = Path("artifacts/faiss")
    embedding_model: str = "BAAI/bge-m3"
    llm_model: str | None = None
    allow_index_load: bool = False
    sample_k: int = 5
    threshold: float = 0.25
    seed: int | None = None
    openai_api_key: str | None = field(default=None, repr=False)
    openai_base_url: str | None = field(default=None, repr=False)
    kg_url: str | None = field(default=None, repr=False)
    kg_key: str | None = field(default=None, repr=False)
    translation_url: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.sample_k < 1:
            raise ValueError("sample_k must be at least 1")
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        """Read the notebook's environment settings and apply explicit overrides."""
        values = {
            "corpus_dir": Path(os.environ.get("MEGARAG_CORPUS_DIR") or cls.corpus_dir),
            "index_dir": Path(os.environ.get("MEGARAG_INDEX_DIR") or cls.index_dir),
            "embedding_model": os.environ.get("MEGARAG_EMBEDDING_MODEL") or cls.embedding_model,
            "llm_model": os.environ.get("MEGARAG_LLM_MODEL"),
            "openai_api_key": os.environ.get("OPENAI_API_KEY"),
            "openai_base_url": os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE"),
            "kg_url": os.environ.get("MEGARAG_KG_URL"),
            "kg_key": os.environ.get("MEGARAG_KG_KEY"),
            "translation_url": os.environ.get("MEGARAG_TRANSLATION_URL"),
        }
        return cls(**(values | overrides))


def extract_final_decision(answer: str) -> str:
    """Extract a yes/no decision line, rejecting missing or conflicting labels."""
    decisions = {
        match[1].lower()
        for line in answer.splitlines()
        if (match := _DECISION_LINE.fullmatch(line.strip()))
    }
    if len(decisions) != 1:
        raise ValueError("The answer must contain an unambiguous yes/no FINAL DECISION line")
    return decisions.pop()


def _evidence_text(path: Path, contents: bytes) -> Iterator[tuple[str, str]]:
    if path.suffix.lower() == ".pdf":
        import fitz

        with fitz.open(stream=contents, filetype="pdf") as pdf:
            yield path.name, "\n".join(page.get_text() for page in pdf)
        return

    data = json.loads(contents)
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError(f"Evidence JSON must contain an array of strings: {path}")
    for index, text in enumerate(data):
        yield f"{path.name}#{index}", text


def _token_windows(tokens: list[int], encoding, max_tokens: int) -> Iterator[str]:
    start = 0
    while start < len(tokens):
        for end in range(min(start + max_tokens, len(tokens)), start, -1):
            try:
                chunk = encoding.decode(tokens[start:end], errors="strict")
            except UnicodeDecodeError:
                continue
            if len(encoding.encode(chunk, disallowed_special=())) <= max_tokens:
                yield chunk
                start = end
                break
        else:
            raise ValueError("A Unicode character cannot fit within the chunk token limit")


def _sentence_chunks(text: str, encoding, max_tokens: int = 1024) -> Iterator[str]:
    from nltk.tokenize import sent_tokenize

    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    chunk = ""
    for sentence in sent_tokenize(text):
        tokens = encoding.encode(sentence, disallowed_special=())
        if len(tokens) > max_tokens:
            if chunk:
                yield chunk
                chunk = ""
            yield from _token_windows(tokens, encoding, max_tokens)
        elif chunk:
            combined = f"{chunk} {sentence}"
            if len(encoding.encode(combined, disallowed_special=())) > max_tokens:
                yield chunk
                chunk = sentence
            else:
                chunk = combined
        else:
            chunk = sentence
    if chunk:
        yield chunk


def _artifact_hashes(directory: Path) -> dict[str, dict[str, int | str]]:
    signatures = {}
    for name in _INDEX_FILES:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing index file: {path}")
        digest = sha256()
        size = 0
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                size += len(block)
        signatures[name] = {"size_bytes": size, "sha256": digest.hexdigest()}
    return signatures


def _index_dependency_versions() -> dict[str, str]:
    installed = {}
    for distribution in _INDEX_DEPENDENCIES:
        try:
            installed[distribution] = version(distribution)
        except PackageNotFoundError:
            continue
    return installed


def _embedding_model_identifier(model: str) -> str:
    path = Path(model)
    if path.is_absolute() or PureWindowsPath(model).is_absolute() or path.is_dir():
        return "local-path-sha256:" + sha256(os.fsencode(path.resolve())).hexdigest()
    return model


def _index_options() -> dict[str, object]:
    from langchain_community.vectorstores.utils import DistanceStrategy

    return {
        "distance_strategy": DistanceStrategy(_INDEX_CONFIGURATION["distance_strategy"]),
        "normalize_L2": _INDEX_CONFIGURATION["normalize_l2"],
    }


def index_identity(settings: Settings) -> dict[str, object]:
    """Return verified file signatures and model identity without loading the index."""
    directory = Path(settings.index_dir)
    signatures = _artifact_hashes(directory)
    manifest_path = directory / "manifest.json"
    manifest_digest = None
    embedding_model = _embedding_model_identifier(settings.embedding_model)
    if manifest_path.exists() or manifest_path.is_symlink():
        raw_manifest = manifest_path.read_bytes()
        try:
            manifest = json.loads(raw_manifest)
        except ValueError:
            raise ValueError(f"Invalid index manifest: {manifest_path}") from None
        if (
            not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != _INDEX_SCHEMA_VERSION
            or manifest.get("format") != _INDEX_FORMAT
        ):
            raise ValueError(f"Unsupported index manifest format or version: {manifest_path}")
        if manifest.get("embedding_model") != embedding_model:
            raise ValueError(
                "Index embedding model differs from the configured model. "
                "Use the embedding model from the index build or rebuild the index."
            )
        if (
            manifest.get("chunking") != _CHUNKING
            or manifest.get("index") != _INDEX_CONFIGURATION
            or type(manifest.get("chunks")) is not int
            or manifest["chunks"] < 1
        ):
            raise ValueError(f"Unsupported index configuration: {manifest_path}")
        if manifest.get("artifacts") != signatures:
            raise ValueError(f"Index artifact integrity check failed: {manifest_path}")
        manifest_digest = sha256(raw_manifest).hexdigest()

    return {
        "format": _INDEX_FORMAT,
        "embedding_model": embedding_model,
        "artifacts": signatures,
        "manifest_sha256": manifest_digest,
    }


def build_index(settings: Settings) -> int:
    """Build a FAISS evidence index in a new directory and return its chunk count."""
    corpus = Path(settings.corpus_dir)
    destination = Path(settings.index_dir)
    if not corpus.is_dir():
        raise FileNotFoundError(f"Evidence corpus directory does not exist: {corpus}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new index directory: {destination}")

    paths = [
        path for path in sorted(corpus.iterdir())
        if path.is_file() and path.suffix.lower() in {".pdf", ".json"}
    ]
    if not paths:
        raise ValueError(f"No evidence PDFs or JSON files found in {corpus}")

    import tiktoken
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    encoding = tiktoken.get_encoding(_CHUNKING["encoding"])
    documents = []
    evidence = []
    for path in paths:
        contents = path.read_bytes()
        evidence.append({
            "file": path.name, "size_bytes": len(contents), "sha256": sha256(contents).hexdigest(),
        })
        for source, text in _evidence_text(path, contents):
            documents.extend(
                Document(page_content=chunk, metadata={"source": source})
                for chunk in _sentence_chunks(text, encoding, max_tokens=_CHUNKING["max_tokens"])
            )
    if not documents:
        raise ValueError(f"No searchable text found in {corpus}")

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vectorstore = FAISS.from_documents(documents, embeddings, **_index_options())
    index_configuration = {
        "type": type(vectorstore.index).__name__,
        "distance_strategy": vectorstore.distance_strategy.value,
        "normalize_l2": vectorstore._normalize_L2,
    }
    if index_configuration != _INDEX_CONFIGURATION:
        raise ValueError("The generated FAISS index has an unsupported configuration")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".faiss-build-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "index"
        vectorstore.save_local(str(staged))
        manifest = {
            "schema_version": _INDEX_SCHEMA_VERSION,
            "format": _INDEX_FORMAT,
            "embedding_model": _embedding_model_identifier(settings.embedding_model),
            "chunking": _CHUNKING,
            "index": index_configuration,
            "chunks": len(documents),
            "evidence": evidence,
            "artifacts": _artifact_hashes(staged),
            "dependency_versions": _index_dependency_versions(),
        }
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        (staged / "manifest.json").write_bytes(manifest_json.encode("utf-8"))
        staged.rename(destination)
    return len(documents)


def _load_index(settings: Settings) -> FAISS:
    if not settings.allow_index_load:
        raise ValueError("Enable index loading only for a FAISS index you trust")
    index_directory = Path(settings.index_dir)
    index_identity(settings)

    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return FAISS.load_local(
        str(index_directory), embeddings, allow_dangerous_deserialization=True, **_index_options(),
    )


def _create_generator(settings: Settings) -> Callable[[str, float], str]:
    if not settings.llm_model or not settings.openai_api_key:
        raise ValueError("Set MEGARAG_LLM_MODEL and OPENAI_API_KEY before generation")

    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=60,
    )

    def generate(prompt: str, temperature: float) -> str:
        answer = model.invoke(prompt, temperature=temperature).content
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("The model returned no text")
        return answer.strip()

    return generate


def _validate_kg_settings(settings: Settings) -> None:
    if bool(settings.kg_url) != bool(settings.kg_key):
        raise ValueError("Supply MEGARAG_KG_URL and MEGARAG_KG_KEY together")
    for name, value in (
        ("MEGARAG_KG_URL", settings.kg_url),
        ("MEGARAG_TRANSLATION_URL", settings.translation_url),
    ):
        if value:
            url = urlsplit(value)
            if url.scheme != "https" or not url.hostname or url.username is not None:
                raise ValueError(f"{name} must be an HTTPS endpoint without embedded credentials")


def _request_data(endpoint: str, parameters: dict, service: str):
    import requests

    try:
        response = requests.get(endpoint, params=parameters, timeout=5, allow_redirects=False)
        if response.status_code == 200:
            return response.json()
    except (requests.RequestException, ValueError):
        # A request exception may include the URL containing the service key.
        pass
    raise RuntimeError(f"{service} request failed") from None


def _kg_context(settings: Settings, question: str) -> str:
    if not settings.kg_url:
        return ""

    def translate(text: str, source: str, target: str) -> str:
        if not settings.translation_url:
            return text
        data = _request_data(
            settings.translation_url, {"text": text, "from": source, "to": target}, "Translation"
        )
        if not isinstance(data, dict) or not isinstance(data.get("data"), str):
            raise ValueError("Translation service must return a string in the 'data' field")
        return data["data"]

    query = translate(question, "en", "zh-CN")
    rows = _request_data(settings.kg_url, {"query": query, "sign": settings.kg_key}, "Knowledge graph")
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != 4 for row in rows):
        raise ValueError("Knowledge graph service must return a list of four-item rows")
    return "\n".join(translate(f"{head} {relation} {tail}", "zh-CN", "en") for _, head, relation, tail in rows)


def _format_evidence(documents: list[Document]) -> str:
    return "\n".join(f"[{number}] {doc.page_content}" for number, doc in enumerate(documents, 1))


def _discrepancy_score(
    answers: list[str], documents: list[Document], encoder: SentenceTransformer
) -> float:
    from nltk.tokenize import sent_tokenize
    from sentence_transformers import util

    divergence = 0.0
    if len(answers) > 1:
        embeddings = encoder.encode(answers)
        distances = 1 - util.cos_sim(embeddings, embeddings)
        count = len(answers)
        divergence = (distances.sum() - distances.diag().sum()).item() / (count * (count - 1))

    answer_sentences = sent_tokenize("\n".join(answers))
    evidence_sentences = [sentence for doc in documents for sentence in sent_tokenize(doc.page_content)]
    coverage = 0.0
    if answer_sentences and evidence_sentences:
        similarities = util.cos_sim(encoder.encode(answer_sentences), encoder.encode(evidence_sentences))
        coverage = (similarities.max(dim=1).values > 0.75).float().mean().item()
    return 0.5 * divergence + 0.5 * (1 - coverage)


def _fuse_candidates(answers: list[str], encoder: SentenceTransformer) -> str:
    decisions = [extract_final_decision(answer) for answer in answers]
    vote = "yes" if decisions.count("yes") >= decisions.count("no") else "no"
    matching = [answer for answer, decision in zip(answers, decisions) if decision == vote]
    if len(matching) == 1:
        return matching[0]

    from sentence_transformers import util

    # The notebook's one-cluster KMeans centroid is the arithmetic mean.
    embeddings = encoder.encode(matching, convert_to_tensor=True)
    center = embeddings.mean(dim=0, keepdim=True)
    representative = util.cos_sim(embeddings, center).argmax().item()
    return matching[representative]


def _mega_answerer(
    settings: Settings, vectorstore: FAISS, generate: Callable[[str, float], str]
) -> Callable[[str], str]:
    from langchain_community.retrievers import BM25Retriever
    from sentence_transformers import CrossEncoder, SentenceTransformer

    documents = [
        vectorstore.docstore.search(doc_id) for doc_id in vectorstore.index_to_docstore_id.values()
    ]
    if not documents:
        raise ValueError("The evidence index contains no documents")
    sparse = BM25Retriever.from_documents(documents, k=5)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    temperatures = Random()

    def retrieve(question: str) -> list[Document]:
        candidates = vectorstore.similarity_search(question, k=5) + sparse.invoke(question)
        deduplicated = list({doc.page_content: doc for doc in candidates}.values())
        if not deduplicated:
            return []
        scores = reranker.predict([(question, doc.page_content) for doc in deduplicated])
        ranked = sorted(zip(deduplicated, scores), key=lambda item: -item[1])
        return [doc for doc, _ in ranked[:10]]

    def answer(question: str) -> str:
        evidence = retrieve(question)
        passages = _format_evidence(evidence)
        triples = _kg_context(settings, question)
        context = (
            f"Question: {question}\n\nRetrieved evidence:\n{passages}\n\n"
            f"Knowledge graph evidence (use when relevant):\n{triples}"
        )
        question_temperatures = temperatures if settings.seed is None else Random(f"{settings.seed}\0{question}")
        candidates = [
            generate(f"{_ANSWER_INSTRUCTIONS}\n\n{context}", question_temperatures.uniform(0.6, 1.0))
            for _ in range(settings.sample_k)
        ]
        if _discrepancy_score(candidates, evidence, encoder) <= settings.threshold:
            return _fuse_candidates(candidates, encoder)

        alternatives = "\n\n".join(candidates)
        followup = generate(
            "Write one focused question that resolves a factual discrepancy or evidence gap "
            f"among these candidate answers.\n\n{context}\n\nCandidate answers:\n{alternatives}",
            0.0,
        )
        extra_evidence = _format_evidence(retrieve(followup))
        return generate(
            f"{_ANSWER_INSTRUCTIONS}\n\n{context}\n\nClarifying question: {followup}\n\n"
            f"Additional evidence:\n{extra_evidence}\n\nCandidate answers:\n{alternatives}",
            0.0,
        )

    return answer


def create_answerer(settings: Settings, mode: str) -> Callable[[str], str]:
    """Create a notebook-derived answerer for MEGA-RAG or one of its two baselines."""
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}")
    if mode == "mega_rag":
        _validate_kg_settings(settings)

    generate = _create_generator(settings)
    if mode == "llm_only":
        return lambda question: generate(f"{_ANSWER_INSTRUCTIONS}\n\nQuestion: {question}", 0.0)

    vectorstore = _load_index(settings)
    if mode == "mega_rag":
        return _mega_answerer(settings, vectorstore, generate)

    def dense_answer(question: str) -> str:
        evidence = _format_evidence(vectorstore.similarity_search(question, k=6))
        return generate(f"{_ANSWER_INSTRUCTIONS}\n\nQuestion: {question}\n\nEvidence:\n{evidence}", 0.0)

    return dense_answer
