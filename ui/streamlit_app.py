# ui/streamlit_app.py

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from src.query_engine import InsuranceQnAEngine


st.set_page_config(
    page_title="Insurance Policy Q&A Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Insurance Policy Q&A Assistant")
st.write(
    "Ask questions about the uploaded insurance policy documents. "
    "The assistant will answer using retrieved policy text."
)


@st.cache_resource
def load_engine() -> InsuranceQnAEngine:
    return InsuranceQnAEngine()


engine = load_engine()

if "question" not in st.session_state:
    st.session_state["question"] = ""

question = st.text_input(
    "Enter your question",
    placeholder="Example: What does the policy cover?",
    key="question",
)

col1, col2 = st.columns([1, 4])

with col1:
    ask_button = st.button("Ask", use_container_width=True)

with col2:
    clear_button = st.button("Clear", use_container_width=True)

if clear_button:
    st.session_state["question"] = ""
    st.rerun()

if ask_button and question.strip():
    with st.spinner("Searching policy documents..."):
        try:
            result = engine.ask_with_sources(question)
            answer = result["answer"]
            docs = result["docs"]

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Citations")
            unique_sources = []
            seen = set()

            for doc in docs:
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "Unknown")
                key = (source, page)
                if key not in seen:
                    seen.add(key)
                    unique_sources.append((source, page))

            if unique_sources:
                for source, page in unique_sources:
                    st.write(f"- {source} — page {page}")
            else:
                st.write("No citations available.")

            with st.expander("Retrieved chunks"):
                for i, doc in enumerate(docs, start=1):
                    source = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", "Unknown")
                    st.markdown(f"**Chunk {i}**")
                    st.caption(f"Source: {source} | Page: {page}")
                    st.write(doc.page_content)
                    if i != len(docs):
                        st.divider()

        except Exception as e:
            st.error(f"Error: {e}")

elif ask_button and not question.strip():
    st.warning("Please enter a question before clicking Ask.")

st.divider()

st.subheader("Example questions")
st.markdown(
    """
- What is covered under third-party liability?
- What are the exclusions in this policy?
- How can a claim be made?
- Under what conditions can the policy be cancelled?
- Explain all the insurance policies.
"""
)