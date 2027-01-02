
import hashlib
import streamlit as st
from html import escape
from pathlib import Path
from store import (
    store_vectors,
    get_collection,
    is_document_indexed
)


# Page configuration
st.set_page_config(
    page_title="College Notes AI | Study Assistant",
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def load_css():

    css_path = (
        Path(__file__).parent
        / "assets"
        / "style.css"
    )

    if css_path.exists():

        css = css_path.read_text(
            encoding="utf-8"
        )

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )


load_css() 

# Initialize conversation state
if "messages" not in st.session_state:
    st.session_state.messages = []


# Clear current conversation
def clear_chat():
    st.session_state.messages = []

# Professional dashboard header
def render_dashboard_header():

    st.html("""
        <div class="dashboard-header">
            <div class="dashboard-eyebrow">
                Your AI Study Workspace
            </div>
            <div class="dashboard-title">
                College Notes AI
            </div>
            <div class="dashboard-subtitle">
                Learn smarter. Ask questions.
                Explore your academic knowledge.
            </div>
        </div>
    """)

# Knowledge base dashboard cards
def render_dashboard_cards(pdf_count, chunk_count):

    if chunk_count > 0:

        status = "Ready"
        status_icon = "✓"
        status_class = "card-green"
        status_description = "Indexed content available"

    else:

        status = "Empty"
        status_icon = "!"
        status_class = "card-amber"
        status_description = "Upload notes to get started"

    cards = [
        {
            "icon": "📄",
            "label": "Saved Documents",
            "value": str(pdf_count),
            "description": "Academic PDF files",
            "color": "card-indigo"
        },
        {
            "icon": "🗄️",
            "label": "Indexed Chunks",
            "value": str(chunk_count),
            "description": "Searchable knowledge",
            "color": "card-blue"
        },
        {
            "icon": "⚡",
            "label": "Retrieval Engine",
            "value": "Hybrid RAG",
            "description": "Semantic + BM25 + RRF",
            "color": "card-purple"
        },
        {
            "icon": status_icon,
            "label": "Knowledge Base",
            "value": status,
            "description": status_description,
            "color": status_class
        }
    ]

    cards_html = []

    for card in cards:

        cards_html.append(
            f"""
            <div class="dashboard-card">
                <div class="dashboard-card-icon {card['color']}">
                    {escape(card['icon'])}
                </div>
                <div class="dashboard-card-label">
                    {escape(card['label'])}
                </div>
                <div class="dashboard-card-value">
                    {escape(card['value'])}
                </div>
                <div class="dashboard-card-description">
                    {escape(card['description'])}
                </div>
            </div>
            """
        )

    dashboard_html = (
        '<div class="dashboard-grid">'
        + "".join(cards_html)
        + '</div>'
    )

    st.html(dashboard_html)



# Project paths
BASE_DIR = Path(__file__).parent
data_folder = BASE_DIR / "data"

data_folder.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024


# Initialize vector database
try:

    collection = get_collection()

except Exception as e:

    st.error("Unable to initialize the vector database.")

    print("Database error:", type(e).__name__, str(e))

    st.stop()



# Professional sidebar
with st.sidebar:

    # Application branding
    st.html(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">🎓</div>
            <div>
                <div class="brand-title">
                    College Notes AI
                </div>
                <div class="brand-subtitle">
                    Intelligent Study Workspace
                </div>
            </div>
        </div>
        """
    )

    # Conversation management
    st.html(
        '<div class="sidebar-section-title">'
        'Conversation'
        '</div>'
    )

    st.button(
        "New Chat",
        icon=":material/add:",
        type="primary",
        use_container_width=True,
        on_click=clear_chat
    )

    # Conversation statistics
    question_count = sum(
        message["role"] == "user"
        for message in st.session_state.messages
    )

    answer_count = sum(
        message["role"] == "assistant"
        for message in st.session_state.messages
    )

    chat_col1, chat_col2 = st.columns(2)

    with chat_col1:
        st.metric("Questions", question_count)

    with chat_col2:
        st.metric("Answers", answer_count)

    # Conversation status
    if st.session_state.messages:
        st.caption("🟢 Active conversation")
    else:
        st.caption("Start a new conversation")

    st.divider()

    # Knowledge base section
    st.html(
        '<div class="sidebar-section-title">'
        'Knowledge Base'
        '</div>'
    )

    st.markdown("#### Upload study materials")

    st.caption(
        "Add academic PDFs to your AI knowledge base."
    )
    uploaded_file = st.file_uploader(
        "Upload academic PDF",
        type=["pdf"],
        accept_multiple_files=False,
        label_visibility="collapsed"
    )

    if uploaded_file is not None:

        file_size = uploaded_file.size / (1024 * 1024)

        st.info(
            f"Selected: {uploaded_file.name}\n\n"
            f"Size: {file_size:.2f} MB"
        )

        if st.button(
            "Upload & Index",
            icon=":material/upload:",
            type="primary",
            use_container_width=True
        ):

            file_bytes = uploaded_file.getvalue()

            if len(file_bytes) > MAX_FILE_SIZE:

                st.error(
                    "Maximum file size is 20 MB."
                )

            elif not file_bytes.startswith(b"%PDF-"):

                st.error("Invalid PDF file.")

            else:

                document_id = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                try:

                    if is_document_indexed(document_id):

                        st.warning(
                            "This document is already indexed."
                        )

                    else:

                        filename = Path(
                            uploaded_file.name
                        ).name

                        pdf_path = data_folder / filename

                        # Prevent overwriting different PDFs
                        if pdf_path.exists():

                            existing_hash = hashlib.sha256(
                                pdf_path.read_bytes()
                            ).hexdigest()

                            if existing_hash != document_id:

                                pdf_path = data_folder / (
                                    f"{Path(filename).stem}_"
                                    f"{document_id[:12]}.pdf"
                                )

                        # Save the PDF
                        if not pdf_path.exists():

                            pdf_path.write_bytes(file_bytes)

                        # Index the PDF
                        with st.spinner(
                            "Processing document..."
                        ):

                            added_chunks = store_vectors(
                                pdf_path
                            )

                        if added_chunks > 0:

                            st.success(
                                f"Document indexed successfully! "
                                f"{added_chunks} chunks added."
                            )

                        else:

                            st.info(
                                "No new chunks were added."
                            )

                except Exception as e:

                    st.error(
                        "Unable to process this document."
                    )

                    print(
                        "Upload error:",
                        type(e).__name__,
                        str(e)
                    )

    st.divider()

    # Knowledge base statistics
    pdf_files = sorted(data_folder.glob("*.pdf"))

    current_chunk_count = collection.count()

    # Workspace status
    if current_chunk_count > 0:

        status_text = "Knowledge base ready"
        status_class = "workspace-status"

    else:

        status_text = "Waiting for documents"
        status_class = "workspace-status empty"

    st.markdown(
        f"""
        <div class="{status_class}">
            <span class="status-dot"></span>
            {status_text}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="sidebar-section-title">
            Workspace Overview
        </div>
        """,
        unsafe_allow_html=True
    )

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:

        st.metric(
            "Saved PDFs",
            len(pdf_files)
        )

    with metric_col2:

        st.metric(
            "Chunks",
            current_chunk_count
        )

    st.divider()

    
    # Saved documents
    st.markdown(
        '<div class="sidebar-section-title">'
        'Your Documents'
        '</div>',
        unsafe_allow_html=True
    )

    if pdf_files:

        for pdf in pdf_files:

            safe_filename = escape(pdf.name)

            file_size = pdf.stat().st_size / (
                1024 * 1024
            )

            document_html = (
                '<div class="document-card">'
                '<div class="document-icon">📄</div>'
                '<div class="document-info">'
                f'<div class="document-name">{safe_filename}</div>'
                f'<div class="document-meta">PDF · {file_size:.2f} MB</div>'
                '</div>'
                '</div>'
            )

            st.markdown(
                document_html,
                unsafe_allow_html=True
            )


    else:

        st.caption(
            "No documents uploaded yet."
        )

    st.divider()

    # Sidebar footer
    st.html("""
    <div class="sidebar-footer">
        Hybrid RAG · Powered by Groq
        <br>
        Developed by Akash V R
    </div>
""")


# Get current knowledge base statistics
indexed_chunks = collection.count()

pdf_count = len(
    list(data_folder.glob("*.pdf"))
)


# Display professional dashboard
render_dashboard_header()

render_dashboard_cards(
    pdf_count,
    indexed_chunks
)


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

    st.error(
        "Unable to initialize the RAG backend."
    )

    print(
        "Backend error:",
        type(e).__name__,
        str(e)
    )

    st.stop()

# Check Groq API key

if client is None:

    st.error("Groq API key is missing.")

    st.info(
        "Configure GROQ_API_KEY in your .env "
        "file and restart the application."
    )

    st.stop()


# Question answering section
st.divider()

st.caption(
    "Powered by Hybrid RAG · Groq · "
    "ChromaDB · Sentence Transformers"
)

st.caption(
    "AI-generated answers may be incomplete. "
    "Always verify the source references."
)



# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Render source references
def render_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Source references ({len(sources)})"
    ):

        for i, (filename, page, text) in enumerate(
            sources,
            start=1
        ):

            st.markdown(
                f"**[{i}] {filename}**"
            )

            st.caption(f"Page {page}")

            st.text(text)

            st.divider()


# Display welcome message
if not st.session_state.messages:

    with st.chat_message(
        "assistant",
        avatar=":material/smart_toy:"
    ):

        st.markdown(
            """
            ### Welcome to College Notes AI!

            I'm your AI-powered academic study assistant.

            Ask me questions about your uploaded notes.
            I'll retrieve relevant information and provide
            answers with source references.
            """
        )


# Display existing chat messages
for message in st.session_state.messages:

    avatar = (
        ":material/person:"
        if message["role"] == "user"
        else ":material/smart_toy:"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            render_sources(
                message.get("sources", [])
            )


# Chat input
question = st.chat_input(
    "Ask anything about your academic notes..."
)


# Process new question
if question and question.strip():

    question = question.strip()

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Display user message
    with st.chat_message(
        "user",
        avatar=":material/person:"
    ):

        st.markdown(question)

    # Generate assistant response
    with st.chat_message(
        "assistant",
        avatar=":material/smart_toy:"
    ):

        with st.spinner(
            "Searching your notes and generating an answer..."
        ):

            try:

                answer, sources = answer_question(
                    question
                )

            except Exception as e:

                answer = (
                    "Unable to generate an answer. "
                    "Please check your connection "
                    "and try again."
                )

                sources = []

                print(
                    "Answer error:",
                    type(e).__name__,
                    str(e)
                )

        # Display generated answer
        st.markdown(answer)

        render_sources(sources)
        # Save assistant message
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources
            }
        )

        # Refresh conversation counters
        st.rerun()


# Application footer
st.divider()

st.caption(
    "Powered by Hybrid RAG · Groq · "
    "ChromaDB · Sentence Transformers"
)

st.caption(
    "AI-generated answers may be incomplete. "
    "Always verify the source references."
)