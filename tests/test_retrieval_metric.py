
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings import generate_embeddings
from src.vector_store import load_index, search


# Locate project files
project_root = Path(__file__).resolve().parents[1]
storage_path = project_root / "storage"
ground_truth_path = project_root / "tests" / "retrieval_ground_truth.json"


# Load FAISS index
index = load_index(storage_path / "faiss_index.bin")

# Load ground-truth dataset
with open(ground_truth_path, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


top_k = 3

total_recall = 0
total_precision = 0
evaluated_questions = 0


for item in evaluation_data:

    question = item["question"]
    relevant_ids = set(item["relevant_chunk_ids"])

    # Generate query embedding
    query_embedding = generate_embeddings([question])[0]

    # Retrieve top-k chunks
    results = search(index, query_embedding, top_k=top_k)

    retrieved_ids = {
        result["chunk_id"] for result in results
    }

    # Calculate relevant retrieved chunks
    relevant_retrieved = retrieved_ids.intersection(relevant_ids)

    print("\nQuestion:", question)
    print("Relevant IDs:", relevant_ids)
    print("Retrieved IDs:", retrieved_ids)

    # Handle questions with no relevant chunks
    if not relevant_ids:
        print("Recall@3: Not applicable")
        print("Precision@3: Not applicable")
        print("No relevant chunks expected.")
        continue

    recall = len(relevant_retrieved) / len(relevant_ids)

    precision = len(relevant_retrieved) / len(retrieved_ids)

    print("Recall@3:", round(recall, 3))
    print("Precision@3:", round(precision, 3))

    total_recall += recall
    total_precision += precision
    evaluated_questions += 1


# Calculate average metrics
if evaluated_questions > 0:

    print("\n" + "=" * 50)
    print("OVERALL RETRIEVAL PERFORMANCE")
    print("=" * 50)

    print(
        "Average Recall@3:",
        round(total_recall / evaluated_questions, 3)
    )

    print(
        "Average Precision@3:",
        round(total_precision / evaluated_questions, 3)
    )
