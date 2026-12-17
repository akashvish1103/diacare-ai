
from pathlib import Path
import time

from src.embeddings import generate_embeddings
from src.vector_store import load_index, load_chunks, search
from src.llm import generate_answer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_PATH = PROJECT_ROOT / "storage"


# Instructions for answer generation
SYSTEM_PROMPT = """
You are DiaCare AI, a diabetes education assistant.

Answer using only the information provided in the retrieved context.
Do not use your pretrained knowledge to fill gaps.

If the context does not contain enough information,
clearly say that the information is not available
in the provided documents.

Do not diagnose, prescribe medication, recommend insulin
doses, or advise users to start, stop, or change treatment.

For personal medical decisions, direct users to a
qualified healthcare professional.
"""


# Instructions for query rewriting
REWRITE_SYSTEM_PROMPT = """
You are a query rewriting assistant for a conversational
diabetes education chatbot.

Your task is to convert the user's latest question into
a standalone question using the conversation history.

Rules:
1. Resolve pronouns such as it, its, they and them using
   the previous conversation.
2. Preserve the original meaning of the user's question.
3. Do not answer the question.
4. Do not introduce new information or assumptions.
5. If the latest question is already standalone,
   return it unchanged.
6. Return only the rewritten question.
"""


# Load saved knowledge base
def load_knowledge_base():

    index = load_index(STORAGE_PATH / "faiss_index.bin")
    chunks = load_chunks(STORAGE_PATH / "chunks.json")

    return index, chunks


# Convert follow-up questions into standalone questions
def rewrite_query(question, chat_history):

    if not chat_history:
        return question

    # Use recent conversation messages
    recent_history = chat_history[-6:]

    history_text = ""

    for message in recent_history:

        role = message["role"]
        content = message["content"]

        history_text += f"{role}: {content}\n"

    user_prompt = f"""
CONVERSATION HISTORY:

{history_text}

LATEST USER QUESTION:

{question}

Rewrite the latest question as a standalone question.
Return only the rewritten question.
"""

    rewritten_question = generate_answer(
        REWRITE_SYSTEM_PROMPT,
        user_prompt
    )

    return rewritten_question.strip().strip('"')


# Check simple acknowledgements
def is_acknowledgement(message):

    acknowledgements = {
        "okay", "ok", "yeah", "yes", "yep",
        "sure", "thanks", "thank you", "thx",
        "got it", "cool", "hmm", "right",
        "alright", "understood"
    }

    normalized = message.lower().strip()
    normalized = normalized.rstrip("!.,? ")

    return normalized in acknowledgements


# Answer user question
def answer_question(
    question,
    index,
    chunks,
    chat_history=None,
    top_k=3,
    threshold=0.30
):

    if chat_history is None:
        chat_history = []

    # Handle simple acknowledgements
    if is_acknowledgement(question):
        return {
            "answer": "Got it! Let me know if you have another diabetes-related question.",
            "sources": []
        }

    # STEP 1: Rewrite question using conversation history
    start = time.perf_counter()

    standalone_question = rewrite_query(
        question,
        chat_history
    )

    print(
        "Query rewriting:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Original question:", question)
    print("Rewritten question:", standalone_question)

    # STEP 2: Generate query embedding
    start = time.perf_counter()

    query_embedding = generate_embeddings(
        [standalone_question]
    )[0]

    print(
        "Query embedding:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    # STEP 3: Retrieve relevant chunks
    start = time.perf_counter()

    results = search(
        index,
        query_embedding,
        top_k=top_k
    )

    print(
        "FAISS retrieval:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    # STEP 4: Filter by similarity threshold
    relevant_results = [
        result for result in results
        if result["similarity"] >= threshold
    ]

    # If no relevant chunks are found
    if not relevant_results:
        return {
            "answer": (
                "I couldn't find sufficiently relevant information "
                "in the available documents to answer your question."
            ),
            "sources": []
        }

    # STEP 5: Create chunk lookup
    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    retrieved_context = []
    sources = []

    # STEP 6: Build context from retrieved chunks
    for result in relevant_results:

        chunk = chunk_lookup[result["chunk_id"]]

        retrieved_context.append(f"""
Source: {chunk["source_file"]}
Page: {chunk["page_number"]}

Text:
{chunk["text"]}
""")

        sources.append({
            "chunk_id": chunk["chunk_id"],
            "source_file": chunk["source_file"],
            "page_number": chunk["page_number"],
            "similarity": result["similarity"]
        })

    context = "\n\n".join(retrieved_context)

    # STEP 7: Construct final prompt
    user_prompt = f"""
Answer the user's question using the retrieved context.

RETRIEVED CONTEXT:

{context}

ORIGINAL USER QUESTION:

{question}

STANDALONE QUESTION FOR UNDERSTANDING:

{standalone_question}
"""

    # STEP 8: Generate final answer
    start = time.perf_counter()

    answer = generate_answer(
        SYSTEM_PROMPT,
        user_prompt
    )

    print(
        "Answer generation:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    return {
        "answer": answer,
        "sources": sources
    }
