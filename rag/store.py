import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rag.chunking import chunk_docs
from rag.embeddings import load_embedding_model
from rag.ingestion import load_pdf

load_dotenv()

COLLECTION = "telangana_summit"
KEEP_KEYS = ("source", "page", "start_index", "chunk_id")


def _persist_dir() -> str:
    return os.getenv("CHROMA_DIR", "storage/chroma")


def build_vector_store(
    chunks: list[Document], embedding_model: OpenAIEmbeddings
) -> Chroma:
    """Embed the chunks and store them in a fresh, persistent Chroma collection."""
    if not chunks:
        raise ValueError("chunks must be a non-empty list")

    # Keep only simple metadata that Chroma accepts
    clean = [
        Document(
            page_content=c.page_content,
            metadata={k: c.metadata[k] for k in KEEP_KEYS if k in c.metadata},
        )
        for c in chunks
    ]
    ids = [f"chunk-{c.metadata['chunk_id']}" for c in clean]

    try:
        # Wipe any previous collection so re-running doesn't duplicate chunks
        Chroma(
            collection_name=COLLECTION,
            embedding_function=embedding_model,
            persist_directory=_persist_dir(),
        ).delete_collection()

        return Chroma.from_documents(
            documents=clean,
            embedding=embedding_model,
            ids=ids,
            collection_name=COLLECTION,
            persist_directory=_persist_dir(),
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to build Chroma store: {exc}") from exc


def load_vector_store(embedding_model: OpenAIEmbeddings) -> Chroma:
    """Open the existing Chroma collection from disk."""
    if not os.path.isdir(_persist_dir()):
        raise FileNotFoundError(
            f"No index at '{_persist_dir()}'. Run the ingestion step first."
        )
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embedding_model,
        persist_directory=_persist_dir(),
    )
    if not store.get()["ids"]:
        raise ValueError("The index is empty. Run the ingestion step first.")
    return store


if __name__ == "__main__":
    

    emb = load_embedding_model()

    pages = load_pdf("data/Invest Telangana Global Summit 2026 Report.pdf")
    chunks = chunk_docs(pages, chunk_size=800, chunk_overlap=100)
    build_vector_store(chunks, emb)

    store = load_vector_store(emb)  # reopen from disk to prove persistence
    print("stored chunks:", len(store.get()["ids"]))

    results = store.similarity_search_with_score("Which sector had the most investment?", k=3)
    for doc, score in results:
        print(f"\ndistance={score:.3f} page={doc.metadata['page']} chunk={doc.metadata['chunk_id']}")
        print(doc.page_content[:200])