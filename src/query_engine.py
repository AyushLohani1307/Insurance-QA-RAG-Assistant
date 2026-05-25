# src/query_engine.py

from src.chain import build_qa_chain
from src.vectorstore import load_vectorstore


class InsuranceQnAEngine:
    """
    High-level query engine for the insurance policy QA assistant.

    This wraps vector store loading and the RAG chain into a simple interface.
    """

    def __init__(self):
        self.vectorstore = load_vectorstore()
        self.qa_chain = build_qa_chain(self.vectorstore)

    def ask(self, question: str) -> str:
        """
        Return only the answer text.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        result = self.qa_chain(question)
        return result["answer"]

    def ask_with_sources(self, question: str):
        """
        Return both the answer and retrieved documents.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        return self.qa_chain(question)


if __name__ == "__main__":
    engine = InsuranceQnAEngine()

    question = "What is the claim procedure for this policy?"
    result = engine.ask_with_sources(question)

    print("Question:", question)
    print("\nAnswer:\n", result["answer"])

    print("\nSources:")
    for doc in result["docs"]:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        print(f"- {source}, page {page}")