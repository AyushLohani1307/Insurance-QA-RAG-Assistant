# Insurance Policy Q&A Assistant

A modular RAG-based question answering assistant for insurance policy PDFs.

It uses:
- LangChain
- OpenAI APIs
- FAISS
- GPT-4o-mini
- Streamlit

The system answers questions from uploaded insurance policy documents by retrieving relevant text chunks and generating grounded responses.

---

## Project Domain

**Property & Casualty Insurance**

Selected because:
- it matches the internship domain
- policies are structured and retrieval-friendly
- it is a realistic business use case

---

## Features

- PDF text extraction
- page-level metadata preservation
- overlapping chunking
- OpenAI embeddings
- local FAISS vector storage
- semantic retrieval
- grounded question answering
- Streamlit user interface

---

## Dataset

The project currently uses 3 insurance policy PDFs:

1. Compulsory Personal Accident Policy
2. 3-Year Private Car Liability Policy
3. 5-Year Two Wheeler Liability Policy

---

## Project Structure

```bash
insurance_qna_assistant/
│
├── app.py
├── config.py
├── requirements.txt
├── .env
├── README.md
│
├── data/
│   ├── raw_pdfs/
│   └── vectorstore/
│
├── src/
│   ├── loader.py
│   ├── splitter.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── retriever.py
│   ├── prompt.py
│   ├── chain.py
│   ├── query_engine.py
│   └── utils.py
│
└── ui/
    └── streamlit_app.py