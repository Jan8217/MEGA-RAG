"""Configurable research pipeline adapted from the MEGA-RAG experiment notebook."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from sentence_transformers import SentenceTransformer

_MODES = ("mega_rag", "dense_rag", "llm_only")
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


def _evidence_text(path: Path) -> Iterator[tuple[str, str]]:
    if path.suffix.lower() == ".pdf":
        import fitz

        with fitz.open(path) as pdf:
            yield path.name, "\n".join(page.get_text() for page in pdf)
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError(f"Evidence JSON must contain an array of strings: {path}")
    for index, text in enumerate(data):
        yield f"{path.name}#{index}", text


def _sentence_chunks(text: str, encoding, max_tokens: int = 1024) -> Iterator[str]:
    from nltk.tokenize import sent_tokenize

    chunk: list[str] = []
    token_count = 0
    for sentence in sent_tokenize(text):
        sentence_tokens = len(encoding.encode(sentence, disallowed_special=()))
        if chunk and token_count + sentence_tokens > max_tokens:
            yield " ".join(chunk)
            chunk = []
            token_count = 0
        chunk.append(sentence)
        token_count += sentence_tokens
    if chunk:
        yield " ".join(chunk)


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

    encoding = tiktoken.get_encoding("cl100k_base")
    documents = [
        Document(page_content=chunk, metadata={"source": source})
        for path in paths
        for source, text in _evidence_text(path)
        for chunk in _sentence_chunks(text, encoding)
    ]
    if not documents:
        raise ValueError(f"No searchable text found in {corpus}")

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vectorstore = FAISS.from_documents(documents, embeddings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".faiss-build-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "index"
        vectorstore.save_local(str(staged))
        staged.rename(destination)
    return len(documents)


def _load_index(settings: Settings) -> FAISS:
    if not settings.allow_index_load:
        raise ValueError("Enable index loading only for a FAISS index you trust")
    index_directory = Path(settings.index_dir)
    for name in ("index.faiss", "index.pkl"):
        if not (index_directory / name).is_file():
            raise FileNotFoundError(f"Missing index file: {index_directory / name}")

    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return FAISS.load_local(str(index_directory), embeddings, allow_dangerous_deserialization=True)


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
    temperatures = Random(settings.seed)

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
        candidates = [
            generate(f"{_ANSWER_INSTRUCTIONS}\n\n{context}", temperatures.uniform(0.6, 1.0))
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
