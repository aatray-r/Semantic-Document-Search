# core/vectorstore.py
# Handles saving and searching vectors using ChromaDB.
#
# What is ChromaDB?
#   A vector database — it stores text chunks alongside their embeddings,
#   and can find the most similar chunks for any given query vector.
#
# What is cosine similarity?
#   A way to measure how "similar" two vectors are, regardless of their size.
#   Score of 1.0 = identical meaning, 0.0 = unrelated.

import chromadb

# ChromaDB uses a fixed collection name for this project
COLLECTION_NAME = "documents"


def get_collection(db_path):
    """
    Open (or create) a ChromaDB collection at the given folder path.
    ChromaDB automatically saves everything to disk at db_path.
    """
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # use cosine similarity for ranking
    )
    return collection


def add_chunks(collection, chunks, embeddings):
    """
    Store chunks and their embeddings into ChromaDB.
    ChromaDB has a max batch size of 5461, so we split into smaller batches.
    """
    BATCH_SIZE = 5000  # safe limit under ChromaDB's max

    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks      = chunks[i : i + BATCH_SIZE]
        batch_embeddings  = embeddings[i : i + BATCH_SIZE]

        collection.upsert(
            ids=       [c["id"]     for c in batch_chunks],
            documents= [c["text"]   for c in batch_chunks],
            embeddings= batch_embeddings,
            metadatas= [{"source": c["source"]} for c in batch_chunks],
        )
        print(f"  [vectorstore] Upserted batch {i // BATCH_SIZE + 1} ({len(batch_chunks)} chunks)")

def search(collection, query_vector, top_k):
    """
    Find the top_k most similar chunks to the query vector.
    Returns a list of result dicts with text, source, and similarity score.
    """
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for text, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({
            "text":   text,
            "source": meta["source"],
            # Convert cosine distance → similarity score (higher = better match)
            "score":  round(1 - distance, 4),
        })

    return output
