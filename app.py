
import streamlit as st
from pathlib import Path


# Page configuration
st.set_page_config(
    page_title="College Notes RAG",
    page_icon="📚",
    layout="centered"
)


# Application header
st.title("College Notes RAG")

st.caption(
    "Your AI-powered academic study assistant."
)


# Project paths
BASE_DIR = Path(__file__).parent

data_folder = BASE_DIR / "data"
db_path = BASE_DIR / "chroma_db"


# Check if data folder exists
if not data_folder.is_dir():

    st.error("The data folder is missing.")

    st.info(
        "Create a folder named 'data' in the project "
        "directory and add your academic PDF documents."
    )

    st.stop()


# Check if PDF documents exist
if not any(data_folder.glob("*.pdf")):

    st.warning("No PDF documents found.")

    st.info(
        "Add your academic PDF documents to the data folder "
        "and run the indexing command."
    )

    st.code("python store.py", language="bash")

    st.stop()


# Check if vector database exists
if not db_path.is_dir():

    st.error("Vector database not found.")

    st.info(
        "Generate embeddings and create the vector "
        "database using the following command."
    )

    st.code("python store.py", language="bash")

    st.stop()


# Initialize backend safely
try:

    from ask import answer_question, client
    from search import collection

    indexed_chunks = collection.count()

except Exception as e:

    st.error("Unable to initialize the RAG backend.")

    st.info(
        "Check your dependencies, embedding model "
        "and vector database."
    )

    st.code("python store.py", language="bash")

    print("Backend error:", type(e).__name__, str(e))

    st.stop()


# Check if database contains indexed chunks
if indexed_chunks == 0:

    st.warning("The vector database is empty.")

    st.info(
        "Run the indexing command to process your PDF notes."
    )

    st.code("python store.py", language="bash")

    st.stop()


# Check API key
if client is None:

    st.error("Gemini API key is missing.")

    st.info(
        "Configure GEMINI_API_KEY in your .env file "
        "and restart the application."
    )

    st.stop()


# Display knowledge base information
st.caption(
    f"Knowledge base: {indexed_chunks} indexed chunks"
)

st.divider()


# Store answer between Streamlit reruns
if "answer" not in st.session_state:
    st.session_state.answer = None

if "sources" not in st.session_state:
    st.session_state.sources = []

if "asked_question" not in st.session_state:
    st.session_state.asked_question = ""


# Question input
with st.form("question_form"):

    question = st.text_input(
        "Ask a question from your notes",
        placeholder="What is a neural network?"
    )

    submitted = st.form_submit_button(
        "Ask",
        type="primary",
        use_container_width=True
    )


# Process submitted question
if submitted:

    st.session_state.answer = None
    st.session_state.sources = []
    st.session_state.asked_question = ""

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner(
            "Searching notes and generating answer..."
        ):

            try:

                answer, sources = answer_question(question)

                st.session_state.answer = answer
                st.session_state.sources = sources
                st.session_state.asked_question = question

            except Exception as e:

                st.error(
                    "Unable to generate an answer. "
                    "Please check your connection or "
                    "try again later."
                )

                print(
                    "Error:",
                    type(e).__name__,
                    str(e)
                )


# Display generated answer
if st.session_state.answer is not None:

    st.divider()

    st.subheader("Answer")

    st.caption(st.session_state.asked_question)

    st.markdown(st.session_state.answer)

    # Display sources only when available
    if st.session_state.sources:

        with st.expander("Sources"):

            for i, (filename, page, text) in enumerate(
                st.session_state.sources, start=1
            ):

                st.markdown(f"**[{i}] {filename}**")
                st.caption(f"Page {page}")
                st.text(text)
                st.divider()


# Footer
st.divider()

st.caption(
    "Powered by Gemini · ChromaDB · Sentence Transformers"
)
