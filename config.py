# config.py

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base Paths


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

RAW_PDF_DIR = os.path.join(DATA_DIR, "raw_pdfs")

VECTORSTORE_DIR = os.path.join(
    DATA_DIR,
    "vectorstore",
    "faiss_index"
)


# OpenAI API Configuration


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# Model Configuration


CHAT_MODEL = "gpt-4o-mini"

EMBEDDING_MODEL = "text-embedding-3-small"


# Chunking Configuration


CHUNK_SIZE = 1000

CHUNK_OVERLAP = 150

# Retrieval Configuration


TOP_K = 6

# Generation Configuration


TEMPERATURE = 0


# Validation


if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Please add it to the .env file."
    )