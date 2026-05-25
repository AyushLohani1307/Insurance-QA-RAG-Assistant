# src/utils.py

import os
from typing import List, Optional

from langchain_core.documents import Document


def ensure_directory(path: str) -> None:
    """
    Create a directory if it does not already exist.
    """
    os.makedirs(path, exist_ok=True)


def format_documents(docs: List[Document]) -> str:
    """
    Convert retrieved documents into a readable context string.
    Useful for debugging or manual inspection.
    """
    if not docs:
        return "No documents found."

    formatted = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        text = doc.page_content.strip()

        formatted.append(
            f"Chunk {i}\nSource: {source}\nPage: {page}\nText: {text}"
        )

    return "\n\n" + ("-" * 80) + "\n\n".join(formatted)


def safe_preview(text: Optional[str], max_chars: int = 300) -> str:
    """
    Return a short preview of text for logs or debugging.
    """
    if not text:
        return ""
    return text[:max_chars] + ("..." if len(text) > max_chars else "")


def print_document_stats(docs: List[Document]) -> None:
    """
    Print a simple summary of loaded or chunked documents.
    """
    print(f"Total documents: {len(docs)}")

    if docs:
        print("Sample metadata:", docs[0].metadata)
        print("Sample text preview:", safe_preview(docs[0].page_content))


if __name__ == "__main__":
    sample_docs = [
        Document(page_content="This policy covers third-party liability.", metadata={"source": "policy1.pdf", "page": 2}),
        Document(page_content="Exclusions apply in certain cases.", metadata={"source": "policy1.pdf", "page": 3}),
    ]

    print(format_documents(sample_docs))
    print_document_stats(sample_docs)