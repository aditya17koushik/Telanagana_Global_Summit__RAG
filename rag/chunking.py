from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from rag.ingestion import load_pdf


def chunk_docs(docs:list[Document],chunk_size:int=500,chunk_overlap:int=75) -> list[Document]:
    """Chunk a list of Documents into smaller Documents."""
    if chunk_size <= 0:
         raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
        )
    if not docs:
        raise ValueError("docs must be a non-empty list of Documents")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", " ", ""])

    chunks =  splitter.split_documents(docs)

    for i , chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i


    return chunks   


if __name__ == "__main__":
    pages = load_pdf("data/Invest Telangana Global Summit 2026 Report.pdf")
    print(f"{len(pages)} pages")

    chunks = chunk_docs(pages,chunk_size=800,chunk_overlap=100)
    print(f"{len(chunks)} chunks")
    print(chunks[0].metadata)
    print(chunks[0].page_content[:300])





   