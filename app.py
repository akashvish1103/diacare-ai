
import streamlit as st

from src.rag_pipeline import (
    load_knowledge_base,
    answer_question
)


# Page configuration
st.set_page_config(
    page_title="DiaCare AI",
    page_icon="🩺",
    layout="centered"
)


# Application title
st.title("🩺 DiaCare AI")
st.caption("Your Diabetes Education Assistant")

st.info(
    "DiaCare AI provides general diabetes education. "
    "It is not a substitute for professional medical advice."
)


# Load knowledge base once
@st.cache_resource
def initialize_knowledge_base():
    return load_knowledge_base()


index, chunks = initialize_knowledge_base()


# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("View sources"):

                unique_sources = sorted({
                    (
                        source["source_file"],
                        source["page_number"]
                    )
                    for source in message["sources"]
                })

                for filename, page in unique_sources:
                    st.write(f"**{filename}** — Page {page}")


# User input
question = st.chat_input("Ask a diabetes-related question...")


if question:

    # Capture previous conversation BEFORE adding new question
    chat_history = st.session_state.messages.copy()

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # Generate conversational RAG answer
    with st.chat_message("assistant"):

        with st.spinner("Understanding your question..."):

            result = answer_question(
                question,
                index,
                chunks,
                chat_history=chat_history
            )

        st.markdown(result["answer"])


        # Display sources
        if result["sources"]:

            with st.expander("View sources"):

                unique_sources = sorted({
                    (
                        source["source_file"],
                        source["page_number"]
                    )
                    for source in result["sources"]
                })

                for filename, page in unique_sources:
                    st.write(f"**{filename}** — Page {page}")


    # Save assistant response and sources
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })
