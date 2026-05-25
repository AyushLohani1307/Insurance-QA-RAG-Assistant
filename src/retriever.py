# src/retriever.py

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import TOP_K
from src.vectorstore import load_vectorstore


def get_retriever(vectorstore: FAISS):
    """
    Return a retriever object from the FAISS vector store.
    """
    return vectorstore.as_retriever(search_kwargs={"k": TOP_K})


def retrieve_relevant_chunks(query: str, vectorstore: FAISS) -> list[Document]:
    """
    Retrieve the top relevant document chunks for a given query.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    retriever = get_retriever(vectorstore)
    return retriever.invoke(query)


if __name__ == "__main__":
    try:
        vectorstore = load_vectorstore()
        query = "What is covered under third-party liability?"
        docs = retrieve_relevant_chunks(query, vectorstore)

        print(f"Retrieved {len(docs)} chunks for query: {query}\n")

        for i, doc in enumerate(docs, start=1):
            print(f"--- Chunk {i} ---")
            print(f"Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Page: {doc.metadata.get('page', 'Unknown')}")
            print(doc.page_content[:500])
            print()
    except Exception as e:
        print(f"Error: {e}")