
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_loader import load_pdf
from src.text_cleaner import clean_text
from src.text_splitter import split_text
from src.embeddings import generate_embeddings

from src.vector_store import (
    create_index,
    add_embeddings,
    search,
    save_index,
    save_chunks
)


# Project paths
project_root = Path(__file__).resolve().parents[1]

pdf_folder = project_root / "data" / "source_pdfs"
storage_path = project_root / "storage"

storage_path.mkdir(parents=True, exist_ok=True)


# STEP 1: Find all PDFs
pdf_files = sorted(pdf_folder.glob("*.pdf"))

if not pdf_files:
    raise ValueError("No PDF files found in source_pdfs folder.")

print("PDFs found:", len(pdf_files))

all_chunks = []


# STEP 2: Load, clean and split every PDF
for pdf_path in pdf_files:

    print(f"\nProcessing: {pdf_path.name}")

    pages = load_pdf(pdf_path)

    print("Pages:", len(pages))

    for page in pages:

        cleaned_text = clean_text(page["text"])

        chunks = split_text(
            cleaned_text,
            chunk_size=100,
            overlap=20
        )

        for chunk in chunks:

            all_chunks.append({
                "chunk_id": len(all_chunks),
                "source_file": pdf_path.name,
                "page_number": page["page_number"],
                "text": chunk
            })


if not all_chunks:
    raise ValueError("No text chunks were extracted from the PDFs.")


# STEP 3: Generate embeddings
print("\nGenerating embeddings for all chunks...")

texts = [chunk["text"] for chunk in all_chunks]

embeddings = generate_embeddings(texts)


# STEP 4: Create FAISS index
index = create_index(embeddings.shape[1])

add_embeddings(index, embeddings)


# STEP 5: Save knowledge base
save_index(index, storage_path / "faiss_index.bin")

save_chunks(all_chunks, storage_path / "chunks.json")


# STEP 6: Display summary
print("\nKnowledge base saved successfully!")

print("PDFs processed:", len(pdf_files))
print("Total chunks:", len(all_chunks))
print("Vectors stored in FAISS:", index.ntotal)


# STEP 7: Test retrieval
query = input("\nAsk a question: ")

query_embedding = generate_embeddings([query])[0]

results = search(index, query_embedding, top_k=3)


# STEP 8: Display retrieved chunks
chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in all_chunks
}

print("\nRETRIEVED DOCUMENT CHUNKS")

for result in results:

    matching_chunk = chunk_lookup[result["chunk_id"]]

    print("\n----------------------------")
    print("Chunk ID:", matching_chunk["chunk_id"])
    print("Source:", matching_chunk["source_file"])
    print("Page:", matching_chunk["page_number"])
    print("Similarity:", result["similarity"])
    print("Text:", matching_chunk["text"])
