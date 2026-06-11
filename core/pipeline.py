# core/pipeline.py
# Glues chunker → embedder → vectorstore together.
# The UI only ever calls these two functions — it never imports core/ directly.

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.chunker    import get_chunks_from_folder
from core.embedder   import embed_texts, embed_query
from core.vectorstore import get_collection, add_chunks, search
from config          import DEFAULT_TOP_K, CHUNK_OVERLAP


def index_folder(folder_path, db_path, chunk_size):
    """
    Full indexing pipeline:
      1. Extract text from all files in folder_path
      2. Split into chunks
      3. Embed each chunk with MiniLM
      4. Save chunks + embeddings to ChromaDB at db_path

    Returns a summary string shown in the UI.
    """
    print(f"\n[pipeline] Indexing folder: {folder_path}")

    # Step 1 & 2: extract + chunk
    chunks = get_chunks_from_folder(folder_path, chunk_size, CHUNK_OVERLAP)
    if not chunks:
        return "No supported files found in that folder."

    # Step 3: embed all chunk texts
    print(f"[pipeline] Embedding {len(chunks)} chunks...")
    texts      = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    # Step 4: store in ChromaDB
    collection = get_collection(db_path)
    add_chunks(collection, chunks, embeddings)

    return f"Done. Indexed {len(chunks)} chunks from {folder_path}."


def search_query(query, db_path, top_k=DEFAULT_TOP_K):
    """
    Full search pipeline:
      1. Embed the query string
      2. Search ChromaDB for the most similar chunks
      3. Return a list of result dicts

    Returns list of {"text": ..., "source": ..., "score": ...}
    """
    print(f"\n[pipeline] Searching: '{query}'")

    # Step 1: embed the query
    query_vector = embed_query(query)

    # Step 2: search ChromaDB
    collection = get_collection(db_path)
    results    = search(collection, query_vector, top_k)

    return results
