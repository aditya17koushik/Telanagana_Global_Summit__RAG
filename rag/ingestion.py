from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF as one Document per page, with tables as markdown."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        loader = PyMuPDFLoader(str(path), mode="page", extract_tables="markdown")
        docs = loader.lazy_load()
    except Exception as exc:
        raise RuntimeError(f"Failed to parse '{path.name}': {exc}") from exc

    # Drop blank pages
    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise ValueError(f"No extractable text in '{path.name}' (scanned PDF?).")

    # Normalize metadata for citations 
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["page"] = int(d.metadata.get("page", 0)) + 1

    return docs


if __name__ == "__main__":
    pages = load_pdf("data/Invest Telangana Global Summit 2026 Report.pdf")
    print(f"{len(pages)} pages")
    print(pages[0].metadata)
    print(pages[0].page_content[:300])