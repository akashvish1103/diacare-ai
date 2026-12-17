
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag_pipeline import load_knowledge_base, answer_question


# Load the knowledge base once
index, chunks = load_knowledge_base()

print("Knowledge base loaded!")
print("Total vectors:", index.ntotal)
print("Total chunks:", len(chunks))


# Ask questions
while True:

    question = input("\nAsk DiaCare AI (type 'exit' to stop): ")

    if question.lower() == "exit":
        break

    result = answer_question(question, index, chunks)

    print("\nDIACARE AI ANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:
        print(
            f"Page: {source['page_number']} | "
            f"Chunk: {source['chunk_id']} | "
            f"Similarity: {source['similarity']:.3f}"
        )
