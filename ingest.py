import os
import sys

from dotenv import load_dotenv

from rag.chunking import chunk_docs
from rag.embeddings import load_embedding_model
from rag.ingestion import load_pdf
from rag.store import build_vector_store

DEFAULT_PDF = "data/Invest Telangana Global Summit 2026 Report.pdf"


def main() -> int:
    load_dotenv()
    pdf_path = os.getenv("PDF_PATH") or DEFAULT_PDF
    try:
        chunk_size = int(os.getenv("CHUNK_SIZE") or 800)
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP") or 100)
    except ValueError:
        print("CHUNK_SIZE and CHUNK_OVERLAP must be whole numbers.", file=sys.stderr)
        return 1

    try:
        pages = load_pdf(pdf_path)
        chunks = chunk_docs(pages, chunk_size, chunk_overlap)
        build_vector_store(chunks, load_embedding_model())
    except (FileNotFoundError, ValueError, EnvironmentError, RuntimeError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(f"Indexed {len(pages)} pages as {len(chunks)} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())