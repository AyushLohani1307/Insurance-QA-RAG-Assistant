# src/chain.py

from typing import List, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from config import CHAT_MODEL, TOP_K
from src.prompt import get_prompt
from src.vectorstore import load_vectorstore


def is_broad_query(question: str) -> bool:
    q = question.lower()
    broad_terms = [
        "explain",
        "summary",
        "summarize",
        "overview",
        "tell me about",
        "what do these policies cover",
        "all the insurance policies",
    ]
    return any(term in q for term in broad_terms)


def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}, Page: {doc.metadata.get('page', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def build_qa_chain(vectorstore=None):
    if vectorstore is None:
        vectorstore = load_vectorstore()

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    prompt: ChatPromptTemplate = get_prompt()

    def rag_chain(question: str) -> Dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        k = 12 if is_broad_query(question) else TOP_K
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)

        context = format_docs(docs)
        messages = prompt.format_messages(context=context, question=question)
        response = llm.invoke(messages)

        answer = response.content if hasattr(response, "content") else str(response)

        return {
            "answer": answer,
            "docs": docs,
        }

    return rag_chain