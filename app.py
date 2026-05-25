# app.py

from src.loader import load_all_pdfs
from src.splitter import split_documents
from src.vectorstore import create_vectorstore, save_vectorstore, load_vectorstore
from src.query_engine import InsuranceQnAEngine


def build_index() -> None:
    """
    Load PDFs, split them into chunks, create the FAISS index,
    and save it locally.
    """
    print("Loading PDFs...")
    docs = load_all_pdfs()

    print("Splitting documents...")
    chunks = split_documents(docs)

    print("Creating vector store...")
    vectorstore = create_vectorstore(chunks)

    print("Saving vector store...")
    save_vectorstore(vectorstore)

    print("Index built and saved successfully.")


def main() -> None:
    """
    Run a simple command-line QA loop.
    """
    engine = InsuranceQnAEngine()

    print("\nInsurance Policy QA Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Ask a question: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a valid question.\n")
            continue

        try:
            answer = engine.ask(question)
            print("\nAnswer:")
            print(answer)
            print()
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    # First run this once to create the index.
    # Uncomment the next line when you want to rebuild the FAISS store.
   #build_index()

    # Then use the QA loop.
    main()