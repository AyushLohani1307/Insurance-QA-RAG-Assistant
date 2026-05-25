# src/embeddings.py

from langchain_openai import OpenAIEmbeddings

from config import EMBEDDING_MODEL


def get_embedding_model() -> OpenAIEmbeddings:
    """
    Create and return the OpenAI embeddings model.
    """
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


if __name__ == "__main__":
    embedding_model = get_embedding_model()

    sample_text = "This policy covers accidental damage and third-party liability."
    vector = embedding_model.embed_query(sample_text)

    print(f"Embedding dimension: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")