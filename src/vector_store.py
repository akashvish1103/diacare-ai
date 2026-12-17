
import faiss
import numpy as np


def create_index(dimension):
    """
    Create a FAISS index for normalized embeddings.
    Inner Product gives cosine similarity for normalized vectors.
    """
    index = faiss.IndexFlatIP(dimension)

    return index


def add_embeddings(index, embeddings):
    """
    Add embedding vectors to the FAISS index.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index.add(embeddings)

    return index


def search(index, query_embedding, top_k=3):
    """
    Search for the top_k most similar vectors.
    """
    query_embedding = np.asarray(
        query_embedding, dtype=np.float32
    ).reshape(1, -1)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "chunk_id": int(idx),
                "similarity": float(score)
            })

    return results


def save_index(index, file_path):
    """Save the FAISS index to disk."""
    faiss.write_index(index, str(file_path))


def load_index(file_path):
    """Load a previously saved FAISS index."""
    return faiss.read_index(str(file_path))



import json


def save_chunks(chunks, file_path):
    """Save original chunks and metadata as JSON."""

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


def load_chunks(file_path):
    """Load original chunks and metadata from JSON."""

    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks
