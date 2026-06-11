# core/embedder.py
# Loads the MiniLM model and converts text into vectors (embeddings).
# An embedding is just a list of 384 numbers that represents the meaning of a text.

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

# Load the model once when this module is imported.
# SentenceTransformer downloads the model on first use (~90MB, cached after that).
print(f"[embedder] Loading model: {EMBEDDING_MODEL}")
model = SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts):
    """
    Convert a list of strings into a list of vectors.
    Used during indexing to embed all chunks.

    texts: ["chunk text 1", "chunk text 2", ...]
    returns: [[0.12, -0.34, ...], [0.56, 0.11, ...], ...]
    """
    return model.encode(texts, show_progress_bar=True).tolist()


def embed_query(query):
    """
    Convert a single search query string into a vector.
    Used during search to embed the user's question.

    query: "what is the conclusion of the paper?"
    returns: [0.21, -0.04, ...]
    """
    return model.encode([query])[0].tolist()
