
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings import generate_embeddings
from src.vector_store import load_index, load_chunks, search


# 1. Load saved knowledge base
project_root = Path(__file__).resolve().parents[1]
storage_path = project_root / "storage"

index = load_index(storage_path / "faiss_index.bin")
chunks = load_chunks(storage_path / "chunks.json")


# 2. Prepare evaluation questions
evaluation_questions = [
    "What is diabetes?",
    "What is type 2 diabetes?",
    "What is insulin resistance?",
    "What is the role of insulin?",
    "What are the different types of diabetes?",
    "What is linear algebra?"
]


# 3. Create chunk lookup
chunk_lookup = {
    chunk["chunk_id"]: chunk for chunk in chunks
}


# 4. Evaluate retrieval
top_k = 3

for question in evaluation_questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    # Generate query embedding
    query_embedding = generate_embeddings([question])[0]

    # Retrieve top 3 chunks
    results = search(
        index,
        query_embedding,
        top_k=top_k
    )

    # Display retrieved information
    for rank, result in enumerate(results, start=1):

        chunk = chunk_lookup[result["chunk_id"]]

        print(f"\nRank: {rank}")
        print("Chunk ID:", chunk["chunk_id"])
        print("Page:", chunk["page_number"])
        print("Similarity:", round(result["similarity"], 3))
        print("Text:", chunk["text"])

print("\nRETRIEVAL EVALUATION COMPLETED")
