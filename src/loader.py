# src/loader.py

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import RAW_PDF_DIR


def get_pdf_files(folder_path: str = RAW_PDF_DIR) -> List[str]:
    """
    Return a list of absolute paths to all PDF files in the given folder.
    """
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"PDF folder not found: {folder_path}")

    pdf_files = [
        os.path.join(folder_path, file_name)
        for file_name in os.listdir(folder_path)
        if file_name.lower().endswith(".pdf")
    ]

    pdf_files.sort()
    return pdf_files


def load_single_pdf(pdf_path: str) -> List[Document]:
    """
    Load one PDF file page by page and return LangChain Document objects.
    Each page becomes one Document with metadata like source and page number.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Add a cleaner source field if needed
        for doc in documents:
            doc.metadata["source"] = os.path.basename(pdf_path)

        return documents

    except Exception as e:
        raise RuntimeError(f"Failed to load PDF '{pdf_path}': {e}")


def load_all_pdfs(folder_path: str = RAW_PDF_DIR) -> List[Document]:
    """
    Load all PDFs from the raw_pdfs folder and return a single combined list
    of page-level Documents.
    """
    all_documents: List[Document] = []
    pdf_files = get_pdf_files(folder_path)

    if not pdf_files:
        raise ValueError(f"No PDF files found in: {folder_path}")

    for pdf_path in pdf_files:
        try:
            docs = load_single_pdf(pdf_path)
            all_documents.extend(docs)
            print(f"Loaded {len(docs)} pages from: {os.path.basename(pdf_path)}")
        except Exception as e:
            print(f"Skipping {os.path.basename(pdf_path)} بسبب error: {e}")

    if not all_documents:
        raise ValueError("No documents were loaded from any PDF files.")

    print(f"Total pages loaded: {len(all_documents)}")
    return all_documents


if __name__ == "__main__":
    docs = load_all_pdfs()
    print(f"\nLoaded {len(docs)} total document pages.")
    print("\nSample metadata:")
    print(docs[0].metadata if docs else "No documents loaded.")