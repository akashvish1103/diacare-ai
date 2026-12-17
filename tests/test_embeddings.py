
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings import generate_embeddings


sentences = [
    "Diabetes affects blood glucose levels.",
    "Diabetes influences blood sugar levels.",
    "The weather is pleasant today."
]

embeddings = generate_embeddings(sentences)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

for i, embedding in enumerate(embeddings):
    print(f"\nSentence {i + 1}:")
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])

# Calculate similarity between sentence vectors

similarity_1_2 = embeddings[0] @ embeddings[1]
similarity_1_3 = embeddings[0] @ embeddings[2]
similarity_2_3 = embeddings[1] @ embeddings[2]

print("\nCOSINE SIMILARITY RESULTS")

print("Sentence 1 vs Sentence 2:", similarity_1_2)
print("Sentence 1 vs Sentence 3:", similarity_1_3)
print("Sentence 2 vs Sentence 3:", similarity_2_3)


from src.vector_store import (
    create_index,
    add_embeddings,
    search
)

# Create FAISS index
index = create_index(embeddings.shape[1])

# Add the three sentence embeddings
add_embeddings(index, embeddings)

print("\nFAISS INDEX")
print("Total vectors stored:", index.ntotal)

# Search using the first sentence as our query

# Get a question from the user
query = input("\nAsk a question: ")

# Convert the question into an embedding
query_embedding = generate_embeddings([query])[0]

# Search FAISS using the query embedding
results = search(index, query_embedding, top_k=3)

print("\nFAISS SEARCH RESULTS")

for result in results:
    chunk_id = result["chunk_id"]

    print("\nChunk ID:", chunk_id)
    print("Sentence:", sentences[chunk_id])
    print("Similarity:", result["similarity"])
