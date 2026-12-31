
import hashlib
import streamlit as st

from pathlib import Path
from store import (
    store_vectors,
    get_collection,
    is_document_indexed
)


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

# Create data folder if it does not exist
data_folder.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024


# Initialize vector database
try:

    collection = get_collection()

except Exception as e:

    st.error("Unable to initialize the vector database.")

    print("Database error:", type(e).__name__, str(e))

    st.stop()


# Sidebar - PDF upload
with st.sidebar:

    st.header("📚 Upload Notes")

    st.caption(
        "Upload academic PDFs to your knowledge base."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False
    )

    if uploaded_file is not None:

        st.write("Filename:", uploaded_file.name)

        st.write(
            f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button(
            "Upload & Index",
            type="primary",
            use_container_width=True
        ):

            file_bytes = uploaded_file.getvalue()

            if len(file_bytes) > MAX_FILE_SIZE:

                st.error("Maximum file size is 20 MB.")

            elif not file_bytes.startswith(b"%PDF-"):

                st.error("Invalid PDF file.")

            else:

                document_id = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                try:

                    if is_document_indexed(document_id):

                        st.warning(
                            "This PDF is already indexed."
                        )

                    else:

                        # Prevent unsafe file paths
                        filename = Path(
                            uploaded_file.name
                        ).name

                        pdf_path = data_folder / filename

                        # Prevent overwriting existing PDFs
                        if pdf_path.exists():

                            existing_hash = hashlib.sha256(
                                pdf_path.read_bytes()
                            ).hexdigest()

                            if existing_hash != document_id:

                                pdf_path = data_folder / (
                                    f"{Path(filename).stem}_"
                                    f"{document_id[:12]}.pdf"
                                )

                        # Save uploaded PDF
                        if not pdf_path.exists():

                            pdf_path.write_bytes(file_bytes)

                        # Automatically index PDF
                        with st.spinner(
                            "Processing PDF and generating embeddings..."
                        ):

                            added_chunks = store_vectors(
                                pdf_path
                            )

                        if added_chunks > 0:

                            st.success(
                                "PDF indexed successfully!"
                            )

                            st.write(
                                f"Chunks added: {added_chunks}"
                            )

                        else:

                            st.info(
                                "No new chunks were added."
                            )

                except Exception as e:

                    st.error("Unable to process the PDF.")

                    print(
                        "Upload error:",
                        type(e).__name__,
                        str(e)
                    )


    st.divider()

    # Display knowledge base information
    st.subheader("Knowledge Base")

    pdf_files = sorted(data_folder.glob("*.pdf"))

    st.metric(
        "Saved PDFs",
        len(pdf_files)
    )

    st.metric(
        "Indexed Chunks",
        collection.count()
    )

    if pdf_files:

        with st.expander("Saved Documents"):

            for pdf in pdf_files:

                st.write(f"📄 {pdf.name}")


# Get current indexed chunk count
indexed_chunks = collection.count()


# Check whether knowledge base is empty
if indexed_chunks == 0:

    st.info(
        "Upload a PDF using the sidebar "
        "to start asking questions."
    )

    st.stop()


# Initialize question-answering backend
try:

    from ask import answer_question, client

except Exception as e:

    st.error("Unable to initialize the RAG backend.")

    print(
        "Backend error:",
        type(e).__name__,
        str(e)
    )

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

                answer, sources = answer_question(
                    question
                )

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

    if st.session_state.sources:

        with st.expander("Sources"):

            for i, (filename, page, text) in enumerate(
                st.session_state.sources,
                start=1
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
