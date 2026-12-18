import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rag.ingestion import load_pdf
from rag.chunking import chunk_docs

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def load_embedding_model() -> OpenAIEmbeddings:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
        )
    model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    embedding_model =  OpenAIEmbeddings(model=model, api_key=api_key)
    return embedding_model



def convert_embeddings(chunks: list[Document], embedding_model: OpenAIEmbeddings) -> list[list[float]]:
    if not chunks:
        raise ValueError("chunks must be a non-empty list")

    texts = [c.page_content for c in chunks]

    try:
        return embedding_model.embed_documents(texts)
    except Exception as exc:
        raise RuntimeError(f"Embedding request failed: {exc}") from exc
if __name__ == "__main__":
  

    pages = load_pdf("data/Invest Telangana Global Summit 2026 Report.pdf")
    chunks = chunk_docs(pages)

    emb = load_embedding_model()
    vectors = convert_embeddings(chunks, emb)
    print(f"{len(chunks)} chunks -> {len(vectors)} vectors of dim {len(vectors[0])}")

    print(vectors[10])