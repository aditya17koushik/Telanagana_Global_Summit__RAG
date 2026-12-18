import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rag.embeddings import load_embedding_model
from rag.store import load_vector_store

load_dotenv()

RRF_C = 60
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_chunks_from_store(store: Chroma) -> list[Document]:
    """Read every stored chunk back out of Chroma."""
    data = store.get()
    if not data["ids"]:
        raise ValueError("The vector store is empty. Run ingestion first.")
    return [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]


def build_retrievers(
    store: Chroma, fetch_k: int = 10
) -> tuple[BaseRetriever, BM25Retriever]:
    """Dense and BM25 retrievers, each returning fetch_k candidates."""
    if fetch_k <= 0:
        raise ValueError("fetch_k must be positive")
    dense = store.as_retriever(search_kwargs={"k": fetch_k})
    bm25 = BM25Retriever.from_documents(load_chunks_from_store(store))
    bm25.k = fetch_k
    return dense, bm25


def rrf_fuse(result_lists: list[list[Document]], c: int = RRF_C) -> list[Document]:
    """Reciprocal Rank Fusion: merge ranked lists, dedupe by chunk_id."""
    scores: dict[int, float] = {}
    docs: dict[int, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            cid = doc.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (c + rank)
            docs[cid] = doc

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [docs[cid] for cid in ranked_ids]


def load_reranker() -> HuggingFaceCrossEncoder:
    name = os.getenv("RERANK_MODEL", DEFAULT_RERANK_MODEL)
    try:
        return HuggingFaceCrossEncoder(model_name=name)
    except Exception as exc:
        raise RuntimeError(f"Could not load reranker '{name}': {exc}") from exc


def rerank(
    query: str,
    docs: list[Document],
    cross_encoder: HuggingFaceCrossEncoder,
    top_n: int = 6,
) -> list[Document]:
    """Score (query, chunk) pairs with the cross-encoder and keep the best top_n."""
    if not docs:
        return []
    try:
        scores = cross_encoder.score([(query, d.page_content) for d in docs])
    except Exception as exc:
        raise RuntimeError(f"Reranking failed: {exc}") from exc

    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    top = []
    for doc, score in ranked[:top_n]:
        doc.metadata["rerank_score"] = float(score)
        top.append(doc)
    return top


def hybrid_search(
    query: str,
    dense: BaseRetriever,
    bm25: BM25Retriever,
    cross_encoder: HuggingFaceCrossEncoder,
    top_n: int = 4,
) -> list[Document]:
    """Dense + BM25 -> RRF -> cross-encoder rerank."""
    if not query.strip():
        raise ValueError("query must not be empty")
    fused = rrf_fuse([dense.invoke(query), bm25.invoke(query)])
    return rerank(query, fused, cross_encoder, top_n)


if __name__ == "__main__":


    store = load_vector_store(load_embedding_model())
    dense, bm25 = build_retrievers(store)
    reranker = load_reranker()

    queries = [
        "Which sector had the most investment?",
        "AdaniConneX 406 MW",
        "What is the RARE zone?",
    ]
    for query in queries:
        print(f"\n=== {query}")
        for doc in hybrid_search(query, dense, bm25, reranker, top_n=4):
            m = doc.metadata
            print(
                f"score={m['rerank_score']:.2f} page={m['page']} chunk={m['chunk_id']}",
                repr(doc.page_content[:80]),
            )