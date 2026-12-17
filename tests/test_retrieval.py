
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings import generate_embeddings
from src.vector_store import load_index, load_chunks, search


# STEP 1: Locate saved knowledge base
project_root = Path(__file__).resolve().parents[1]
storage_path = project_root / "storage"

# STEP 2: Load saved FAISS index and chunks
index = load_index(storage_path / "faiss_index.bin")
chunks = load_chunks(storage_path / "chunks.json")

print("Vectors loaded:", index.ntotal)
print("Chunks loaded:", len(chunks))

# STEP 3: Accept user question
query = input("\nAsk DiaCare AI: ")

# STEP 4: Convert question into embedding
query_embedding = generate_embeddings([query])[0]

# STEP 5: Search saved FAISS index
results = search(index, query_embedding, top_k=3)

# STEP 6: Retrieve original text
chunk_lookup = {
    chunk["chunk_id"]: chunk for chunk in chunks
}

print("\nRETRIEVED CHUNKS")

for result in results:
    chunk = chunk_lookup[result["chunk_id"]]

    print("\n----------------------------")
    print("Chunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Similarity:", result["similarity"])
    print("Text:", chunk["text"])
