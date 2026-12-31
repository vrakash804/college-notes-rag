# College Notes RAG

An AI-powered academic study assistant that uses Retrieval-Augmented Generation (RAG) to answer questions from college PDF notes with verifiable source citations.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-orange)
![Gemini](https://img.shields.io/badge/Google-Gemini-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-green)

## Overview

College Notes RAG is an AI-powered application designed to help students access and understand academic information efficiently.

Instead of manually searching through lengthy PDF documents, students can ask questions in natural language and receive context-grounded answers with references to the original documents and page numbers.

The application combines semantic search, vector embeddings, a persistent vector database and a large language model to provide an interactive academic study experience.

## Problem Statement

Students often face difficulties when searching for specific information across lengthy academic notes.

Traditional keyword-based search has limitations:

- Difficulty understanding the meaning behind questions.
- Time-consuming manual document searching.
- Difficulty locating relevant explanations.
- Lack of summarized answers.
- Potentially unreliable answers from general-purpose AI assistants.

College Notes RAG addresses these challenges by retrieving relevant academic content and using it as context for AI-generated answers.

## Application Preview

![College Notes RAG Interface](screenshots/app-demo.png)

The Streamlit interface allows students to ask questions, receive AI-generated answers with citations and explore the original academic source material.

## Features

### Document Processing

- PDF text extraction using PyPDF.
- Unicode text normalization.
- Recursive text chunking.
- Preservation of document filenames and page numbers.
- Support for indexing multiple academic PDF documents.

### Semantic Search

- Text embeddings using Sentence Transformers.
- all-MiniLM-L6-v2 embedding model.
- 384-dimensional vector representations.
- Persistent vector storage using ChromaDB.
- Similarity-based document retrieval.
- Retrieval of the top three relevant text chunks.

### AI Answer Generation

- Google Gemini integration.
- Context-grounded answer generation.
- Inline source citations.
- Student-friendly explanations.
- Refusal to answer unsupported questions.
- Automatic retries for temporary API failures.

### Web Interface

- Interactive Streamlit application.
- Natural language question input.
- Formatted AI-generated answers.
- Expandable source references.
- Document filenames and page numbers.
- Retrieved source text.
- Loading indicators.
- Empty input validation.
- User-friendly error messages.
- Session state management.

### Security

- Environment-based API key management.
- Private academic documents excluded from Git.
- Local vector database excluded from Git.
- Separation of application code and credentials.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| PyPDF | PDF text extraction |
| LangChain Text Splitters | Recursive text chunking |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Persistent vector database |
| Google Gemini | AI answer generation |
| Google Gen AI SDK | Gemini API integration |
| Streamlit | Interactive web interface |
| Python Dotenv | Environment variable management |
| HTTPX | Network exception handling |
| Git and GitHub | Version control |

## System Architecture

The application consists of two main pipelines: document indexing and question answering.

### Document Indexing Pipeline

    Academic PDF Documents
              |
              v
       PDF Text Extraction
              |
              v
       Text Preprocessing
              |
              v
        Text Chunking
              |
              v
       Embedding Generation
              |
              v
       ChromaDB Vector Store

### Question Answering Pipeline

    User Question
          |
          v
    Streamlit / Terminal
          |
          v
    Question Embedding
          |
          v
    ChromaDB Semantic Search
          |
          v
    Top 3 Relevant Chunks
          |
          v
    Context-Grounded Prompt
          |
          v
       Google Gemini
          |
          v
    Answer with Source Citations

## How It Works

### 1. PDF Extraction

Academic PDF documents are loaded using PyPDF. Text is extracted from individual pages along with metadata containing the original filename and page number.

### 2. Text Preprocessing

Extracted text is normalized using Python's Unicode normalization library to improve text consistency.

### 3. Text Chunking

Documents are divided into smaller overlapping chunks using RecursiveCharacterTextSplitter.

Configuration:

- Chunk size: 500 characters.
- Chunk overlap: 50 characters.

### 4. Embedding Generation

Each text chunk is converted into a 384-dimensional numerical vector using the all-MiniLM-L6-v2 embedding model.

### 5. Vector Storage

Embeddings, text chunks and associated metadata are stored in ChromaDB.

Persistent storage allows the application to reuse indexed documents without regenerating embeddings for every question.

### 6. Semantic Retrieval

The user's question is converted into an embedding using the same embedding model.

ChromaDB retrieves the three most relevant text chunks based on vector distance.

### 7. AI Answer Generation

Retrieved chunks are supplied to Google Gemini as contextual information.

The model is instructed to:

- Answer only from the retrieved context.
- Avoid unsupported information.
- Include source citations.
- Explain concepts clearly.
- Refuse questions that cannot be answered using the provided notes.

### 8. Response Presentation

The generated answer is displayed through the terminal or Streamlit web interface.

Users can expand the Sources section to inspect the retrieved academic content.

## Project Structure

college-notes-rag/
├── app.py
├── ask.py
├── load.py
├── chunk.py
├── embed.py
├── store.py
├── search.py
├── test_pipeline.py
├── check_models.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── TROUBLESHOOTING.md
└── screenshots/
    └── app-demo.png

### File Responsibilities

| File | Description |
|---|---|
| load.py | Extracts PDF text and metadata |
| chunk.py | Splits documents into overlapping chunks |
| embed.py | Generates normalized vector embeddings |
| store.py | Stores documents and embeddings in ChromaDB |
| search.py | Performs semantic similarity search |
| ask.py | Generates context-grounded answers with citations |
| app.py | Provides the Streamlit web interface |
| check_models.py | Utility for discovering available Gemini models |
| requirements.txt | Contains project dependencies |
| config.toml | Optional Streamlit theme configuration |
| README.md | Project overview and usage documentation |
| TROUBLESHOOTING.md | Development challenges and solutions |

The data, chroma_db, venv and .env items are local resources and should not be included in the public repository.

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection
- Google Gemini API key
- Academic PDF documents

### Step 1: Clone the Repository

```bash
git clone https://github.com/vrakash804/college-notes-rag.git
cd college-notes-rag
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Configure the Gemini API Key

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_api_key_here
```

Never share or commit your actual API key.

### Step 6: Add Academic PDF Documents

Create a folder named `data` in the project root.

Place your academic PDF documents inside this folder.

    data/
    |-- subject-module-1.pdf
    |-- subject-module-2.pdf

Only use documents you have permission to process.

### Step 7: Build the Vector Database

```bash
python store.py
```

This command extracts PDF text, creates chunks, generates embeddings and stores the indexed content in ChromaDB.

The initial embedding model download requires internet connectivity.

## Running the Application

### Option 1: Streamlit Web Interface

```bash
python -m streamlit run app.py
```

Open the following URL in your browser:

http://localhost:8501

Enter a question and click the Ask button.

Expand the Sources section to inspect the retrieved academic content.

### Option 2: Terminal Interface

```bash
python ask.py
```

Enter questions directly in the terminal.

To close the application, enter:

```text
exit
```

The commands `stop` and `quit` are also supported.

### Option 3: Semantic Search Only

```bash
python search.py
```

This mode retrieves relevant document chunks without generating an AI answer.

It is useful for debugging retrieval quality and inspecting vector distances.

## Example Usage

### Example 1: Relevant Academic Question

**Question:**

What is a neural network?

**Answer:**

A neural network is a massively parallel distributed processor made up of simple processing units that stores experiential knowledge and makes it available for use.

It resembles the human brain in two main ways:

1. It acquires knowledge through a learning process.
2. It stores acquired knowledge using connection strengths known as synaptic weights.

**Source:** BCA701_DL_Module 1 notes.pdf — Page 3.

### Example 2: Concept Explanation

**Question:**

What is evidential response?

**Answer:**

In pattern classification, evidential response allows a neural network to provide information about both its classification decision and its confidence in that decision.

This confidence information can help reject ambiguous patterns and improve classification performance.

**Source:** BCA701_DL_Module 1 notes.pdf — Page 6.

### Example 3: Unsupported Question

**Question:**

How does SQL INNER JOIN work?

**Answer:**

I don't know based on the provided notes.

The current knowledge base contains Deep Learning notes rather than SQL documentation. The application correctly refused to provide an unsupported answer during testing.

### Example 4: Empty Input

**Input:** Empty question.

**Response:**

Please enter a question.

The application validates user input before attempting answer generation.

## Project Metrics

The following metrics were recorded during initial development and testing using a Deep Learning PDF.

| Metric | Value |
|---|---:|
| Academic PDF documents tested | 1 |
| PDF pages | 16 |
| Indexed text chunks | 67 |
| Chunk size | 500 characters |
| Chunk overlap | 50 characters |
| Embedding dimensions | 384 |
| Retrieved chunks per question | 3 |
| Primary web answer tests passed | 3/3 |
| Empty input validation | Passed |

These metrics describe the initial test dataset and are not fixed application limits.

## Testing and Evaluation

| Test Case | Expected Behavior | Result |
|---|---|---|
| PDF extraction | Extract text and page metadata | Passed |
| Text chunking | Generate overlapping chunks | Passed |
| Embedding generation | Generate 384-dimensional vectors | Passed |
| Vector storage | Store and retrieve indexed chunks | Passed |
| Semantic search | Retrieve relevant academic content | Passed |
| Neural network question | Generate an accurate answer | Passed |
| Evidential response question | Explain the concept correctly | Passed |
| SQL INNER JOIN question | Refuse unsupported question | Passed |
| Empty question | Display input warning | Passed |
| Streamlit initialization | Launch the web interface | Passed |
| Sources expander | Display retrieved text and metadata | Passed |
| Initial citation verification | Match citations with source content | Passed |

The initial tests demonstrate successful core functionality. A larger evaluation dataset is required to measure overall retrieval accuracy and hallucination rates.

## Development Challenges and Troubleshooting

During development, several technical challenges were encountered and addressed.

| Challenge | Solution or Current Status |
|---|---|
| Incorrect PDF Unicode characters | Unicode normalization; some mapping issues remain |
| Incorrect Python file placement | Reorganized the project directory |
| Python indentation errors | Corrected code indentation |
| Hugging Face connection failures | Loaded the embedding model from local cache |
| Duplicate record risks | Implemented ChromaDB upsert |
| Gemini API 404 error | Updated API version and model configuration |
| Gemini API 503 error | Implemented bounded exponential backoff |
| DNS connection failure | Retested successfully after connectivity recovered |
| Unsupported AI answers | Implemented context-grounded prompting |
| Terminal-dependent interface | Developed a Streamlit web application |
| Empty user input | Added input validation |
| Missing file during Git staging | Created and staged the missing documentation file |

Detailed error messages, root causes, solutions and lessons learned are documented separately.

[Read the Development Challenges and Troubleshooting Documentation](TROUBLESHOOTING.md)

## Development Progress

- [x] Day 1 — Project setup and PDF extraction
- [x] Day 2 — Text chunking and preprocessing
- [x] Day 3 — Embedding generation
- [x] Day 4 — ChromaDB and semantic search
- [x] Day 5 — Gemini integration and source citations
- [x] Day 6 — Streamlit web interface
- [ ] Day 7 — Final evaluation and reliability improvements

## Current Limitations

- AI answer generation requires internet connectivity.
- Gemini API availability depends on service availability and usage quotas.
- Retrieval accuracy depends on document quality and question wording.
- Some PDF character-mapping issues remain unresolved.
- The source list currently displays all retrieved chunks, including unused sources.
- Context-grounded prompting reduces but does not eliminate hallucinations.
- Database synchronization requires improvement when documents are removed or changed.
- Initial testing has been conducted using a limited academic dataset.
- The Streamlit application currently runs locally and is not publicly deployed.

## Future Improvements

- Citation validation and filtering.
- Retrieval relevance threshold evaluation.
- Improved PDF text preprocessing.
- Larger academic document collections.
- PDF upload directly through the web interface.
- Subject-wise document filtering.
- Conversation history.
- Improved retrieval accuracy.
- Hybrid keyword and semantic search.
- Retrieval and answer evaluation metrics.
- Database synchronization.
- Cloud deployment.
- Responsive and improved user interface.

## Security and Privacy

The application uses environment variables to manage API credentials.

The following resources should be excluded from version control:

```gitignore
.env
/data/
/chroma_db/
/venv/
__pycache__/
*.pyc
.streamlit/secrets.toml
```

Academic documents and generated vector database files remain local.

However, retrieved document excerpts and user questions are transmitted to the Gemini API during answer generation. Users should avoid processing confidential documents without appropriate permission.

## Skills Demonstrated

This project demonstrates practical experience in:

- Python application development.
- Artificial Intelligence.
- Natural Language Processing.
- Retrieval-Augmented Generation.
- Large Language Model integration.
- Vector embeddings.
- Semantic similarity search.
- Vector database management.
- Prompt engineering.
- API integration.
- Exception handling.
- Web application development.
- Software debugging.
- Git and GitHub.
- Technical documentation.
- AI application testing.

## Project Objectives

- Make academic information easier to access.
- Reduce manual document searching.
- Provide traceable AI-generated answers.
- Explore practical RAG system architecture.
- Understand semantic retrieval and vector databases.
- Develop experience in building end-to-end AI applications.

## Acknowledgements

This project uses the following open-source libraries and AI technologies:

- [Python](https://www.python.org/)
- [PyPDF](https://pypdf.readthedocs.io/)
- [LangChain](https://www.langchain.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [ChromaDB](https://www.trychroma.com/)
- [Google Gemini](https://ai.google.dev/)
- [Streamlit](https://streamlit.io/)

## Author

**Akash V R**

GitHub: [vrakash804](https://github.com/vrakash804)

## Project Status

Under active development as a practical AI engineering project focused on Retrieval-Augmented Generation, Natural Language Processing and academic assistance.
## Dynamic PDF Upload and Indexing

The application supports uploading and indexing academic PDF documents directly through the Streamlit interface.

### Features

- PDF upload through the sidebar.
- Maximum file size of 20 MB.
- PDF file signature validation.
- SHA-256-based document identification.
- Automatic text extraction and chunking.
- Cached Sentence Transformer embedding model.
- Incremental indexing using ChromaDB.
- Duplicate document detection.
- Multiple PDF retrieval.
- Real-time knowledge base statistics.
- AI-generated answers with filename and page-level citations.

### How to Upload Notes

1. Launch the Streamlit application.
2. Select a PDF using the sidebar uploader.
3. Click **Upload & Index**.
4. Wait for automatic processing.
5. Ask questions related to the uploaded notes.
6. Expand the Sources section to verify references.

### Automated Testing

Run the test suite:

```bash
python -m unittest test_pipeline.py -v
```

The project includes eight automated tests covering semantic retrieval, source metadata, document hashing, document IDs, input validation, missing API keys, unsupported-response handling and API retry behaviour.

Gemini API responses are mocked during automated testing to reduce dependency on external service availability.

**Latest test result:** 8/8 tests passed.

### Data Privacy

API credentials, uploaded academic PDFs, local vector databases and database backups are excluded from version control through `.gitignore`.
The core RAG pipeline and interactive web interface have been implemented successfully. Further evaluation and reliability improvements are in progress.