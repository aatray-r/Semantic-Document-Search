# config.py
# Central place for all settings.
# Change values here — nothing else needs to be touched.

# Embedding model (downloads automatically on first run, ~90MB)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# How many characters per chunk (not tokens)
DEFAULT_CHUNK_SIZE = 500

# How many characters overlap between consecutive chunks
# Overlap helps avoid cutting a sentence mid-thought at chunk boundaries
CHUNK_OVERLAP = 50

# Default folder where ChromaDB saves its files
DEFAULT_DB_PATH = "./chroma_db"

# How many results to return for a search query
DEFAULT_TOP_K = 5
