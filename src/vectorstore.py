# src/vectorstore.py

import os
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import VECTORSTORE_DIR
from src.embeddings import get_embedding_model


def create_vectorstore(documents: List[Document]) -> FAISS:
    """
    Create a FAISS vector store from document chunks.
    """
    if not documents:
        raise ValueError("No documents provided for vector store creation.")

    embedding_model = get_embedding_model()
    vectorstore = FAISS.from_documents(documents, embedding_model)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, save_path: str = VECTORSTORE_DIR) -> None:
    """
    Save FAISS vector store locally.
    """
    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)


def load_vectorstore(save_path: str = VECTORSTORE_DIR) -> FAISS:
    """
    Load a saved FAISS vector store from disk.
    """
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"Vectorstore directory not found: {save_path}")

    embedding_model = get_embedding_model()
    return FAISS.load_local(
        save_path,
        embedding_model,
        allow_dangerous_deserialization=True
    )


if __name__ == "__main__":
    from loader import load_all_pdfs
    from splitter import split_documents

    docs = load_all_pdfs()
    chunks = split_documents(docs)

    vs = create_vectorstore(chunks)
    save_vectorstore(vs)

    print(f"Vector store created and saved to: {VECTORSTORE_DIR}")