# src/splitter.py

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split page-level documents into smaller overlapping chunks.

    Each chunk keeps the original metadata, so source and page number
    remain available during retrieval.
    """
    if not documents:
        raise ValueError("No documents provided for splitting.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Document splitting produced no chunks.")

    return chunks


if __name__ == "__main__":
    from src.loader import load_all_pdfs

    docs = load_all_pdfs()
    chunks = split_documents(docs)

    print(f"Loaded pages: {len(docs)}")
    print(f"Created chunks: {len(chunks)}")
    print("\nSample chunk metadata:")
    print(chunks[0].metadata if chunks else "No chunks created.")
    print("\nSample chunk text:")
    print(chunks[0].page_content[:500] if chunks else "No text available.")