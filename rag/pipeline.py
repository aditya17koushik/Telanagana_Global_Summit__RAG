from dataclasses import dataclass

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI

from rag.embeddings import load_embedding_model
from rag.generation import NO_ANSWER, generate_answer, load_llm, sanitize_question
from rag.guardrails import check_input, check_output, is_relevant
from rag.retrival import build_retrievers, hybrid_search, load_reranker
from rag.store import load_vector_store


@dataclass
class RagPipeline:
    dense: BaseRetriever
    bm25: BM25Retriever
    reranker: HuggingFaceCrossEncoder
    llm: ChatOpenAI


@dataclass
class RagResult:
    answer: str
    docs: list[Document]
    warnings: list[str]


def build_pipeline() -> RagPipeline:
    """Load everything once: index, retrievers, reranker, LLM."""
    store = load_vector_store(load_embedding_model())
    dense, bm25 = build_retrievers(store)
    return RagPipeline(dense, bm25, load_reranker(), load_llm())


def ask(pipeline: RagPipeline, question: str, top_n: int = 5) -> RagResult:
    """Question -> guarded answer, supporting chunks, and warnings."""
    question = check_input(sanitize_question(question))

    docs = hybrid_search(
        question, pipeline.dense, pipeline.bm25, pipeline.reranker, top_n=top_n
    )
    if not is_relevant(docs):  # skip the LLM entirely
        return RagResult(NO_ANSWER, [], [])

    answer = generate_answer(question, docs, pipeline.llm)
    answer, warnings = check_output(answer, docs)
    return RagResult(answer, docs, warnings)