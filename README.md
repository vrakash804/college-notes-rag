# College Notes RAG

An AI-powered academic study assistant that uses Retrieval-Augmented Generation (RAG), hybrid search and Groq to answer questions from academic PDF documents with traceable source citations.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-orange)
![Groq](https://img.shields.io/badge/LLM-Groq-orange)
![Tests](https://img.shields.io/badge/Tests-33%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-In%20Development-green)

## Overview

College Notes RAG helps students access and understand academic information without manually searching through lengthy PDF documents.

The application combines semantic embeddings, BM25 keyword search, Reciprocal Rank Fusion, relevance filtering and large language models to generate context-grounded academic answers.

Students can upload PDF documents directly through the web interface, ask natural language questions and inspect the retrieved source material.

## Application Preview

![College Notes RAG Interface](screenshots/app-demo.png)

The preview may show an earlier development version of the interface.

## Problem Statement

Students often face difficulties finding specific information across lengthy academic notes.

Traditional document search has several limitations:

- Difficulty understanding natural language questions.
- Time-consuming manual searching.
- Limited contextual understanding.
- Lack of summarized explanations.
- Potentially unsupported answers from general-purpose AI assistants.

College Notes RAG addresses these challenges through hybrid information retrieval and context-grounded answer generation.

## Key Features

### Dynamic PDF Processing

- Upload academic PDFs through the Streamlit sidebar.
- Maximum upload size of 20 MB.
- PDF file signature validation.
- SHA-256-based document identification.
- Duplicate document detection.
- Unicode normalization and text cleaning.
- Configurable recursive text chunking.
- Incremental document indexing.
- Persistent document storage.
- Filename and page-level metadata.

### Hybrid Information Retrieval

- Semantic search using Sentence Transformers.
- BM25 keyword-based retrieval.
- Reciprocal Rank Fusion (RRF).
- Cosine similarity-based relevance filtering.
- Retrieval from multiple academic documents.
- Automatic rejection of questions without sufficiently relevant context.
- Retrieval of up to five context chunks for answer generation.

### AI Answer Generation

- Groq integration using `openai/gpt-oss-20b`.
- Structured JSON-based context.
- Context-grounded system instructions.
- Student-friendly academic explanations.
- Inline source citations.
- Individual and grouped citation validation.
- Partial answers when context is incomplete.
- Unsupported-question fallback responses.
- Instructions designed to reduce document-based prompt injection risks.

### Reliability and Error Handling

- Bounded exponential backoff.
- Automatic retries for temporary API failures.
- Network and timeout error handling.
- Rate-limit and quota error handling.
- Authentication and permission error handling.
- Invalid model error handling.
- User-friendly error messages.

### Interactive Web Interface

- Streamlit-based application.
- Dynamic PDF upload and indexing.
- Knowledge base statistics.
- Natural language question input.
- Formatted AI-generated answers.
- Expandable source references.
- Document filenames and page numbers.
- Retrieved source text.
- Loading indicators.
- Session-based chat history and New Chat controls.
- Custom dark theme and knowledge base dashboard.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| PyPDF | PDF text extraction |
| FontTools | PDF font processing support |
| LangChain Text Splitters | Recursive text chunking |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Numerical operations |
| ChromaDB | Persistent vector database |
| Rank-BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid ranking |
| Groq | AI answer generation |
| Groq Python SDK | Groq API integration |
| Streamlit | Interactive web interface |
| Python Dotenv | Environment configuration |
| HTTPX | Network exception handling |
| Unittest | Automated testing |
| Git and GitHub | Version control |

## System Architecture

### Document Indexing Pipeline

```mermaid
flowchart TD
    A[Academic PDF Upload] --> B[File Validation]
    B --> C[SHA-256 Document Identification]
    C --> D{Already Indexed?}
    D -->|Yes| E[Skip Duplicate]
    D -->|No| F[PDF Text Extraction]
    F --> G[Text Cleaning]
    G --> H[Recursive Chunking]
    H --> I[Embedding Generation]
    I --> J[ChromaDB Vector Store]
```

### Question Answering Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Input Validation]
    B --> C[Semantic Search]
    B --> D[BM25 Keyword Search]
    C --> E[Reciprocal Rank Fusion]
    D --> E
    E --> F[Cosine Similarity Filtering]
    F --> G{Relevant Context?}
    G -->|No| H[Unsupported Question Response]
    G -->|Yes| I[Top 5 Context Chunks]
    I --> J[Structured Grounded Prompt]
    J --> K[Groq API]
    K --> L[Citation Validation]
    L --> M[Answer and Source References]
```

## Retrieval Configuration

| Parameter | Value |
|---|---|
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Chunk size | 500 characters |
| Chunk overlap | 50 characters |
| Semantic retrieval | ChromaDB |
| Keyword retrieval | BM25 |
| Ranking method | Reciprocal Rank Fusion |
| RRF constant | 60 |
| Default candidate pool | 20 |
| Minimum cosine similarity | 0.40 |
| Maximum answer context chunks | 5 |
| Groq model | openai/gpt-oss-20b |
| Temperature | 0.1 |
| Maximum API attempts | 3 |
| Retry delays | 2 and 4 seconds |

These settings are configurable development parameters rather than universally optimal values.

## Project Structure

```text
college-notes-rag/
|-- app.py
|-- ask.py
|-- load.py
|-- chunk.py
|-- embed.py
|-- store.py
|-- search.py
|-- check_models.py
|-- evaluate_retrieval.py
|-- evaluation_results.json
|-- test_pipeline.py
|-- test_api.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- README.md
|-- TROUBLESHOOTING.md
|-- .streamlit/
|   |-- config.toml
|-- assets/
|   |-- style.css
|-- screenshots/
|   |-- app-demo.png
```

### File Responsibilities

| File | Responsibility |
|---|---|
| load.py | PDF extraction and text cleaning |
| chunk.py | Configurable recursive text chunking |
| embed.py | Cached model and normalized embeddings |
| store.py | Incremental indexing and duplicate detection |
| search.py | Hybrid retrieval and relevance filtering |
| ask.py | Grounded answer generation and API handling |
| app.py | Streamlit web application |
| assets/style.css | Custom dashboard and chat styling |
| evaluate_retrieval.py | Retrieval performance evaluation |
| evaluation_results.json | Recorded evaluation metrics |
| test_pipeline.py | Automated pipeline tests |
| test_api.py | Automated API reliability tests |
| check_models.py | Groq model discovery utility |
| TROUBLESHOOTING.md | Development challenges and solutions |

Local PDFs, credentials, virtual environments and vector databases are excluded from the public repository.

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection
- Groq API key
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

### Step 5: Configure the API Key

Obtain a Groq API key from:

https://console.groq.com/keys

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit or share your actual API key.

If the configured Groq model is unavailable for your account, use `check_models.py` to inspect available models and update `GROQ_MODEL` in `.env`.

## Running the Application

### Option 1: Streamlit Web Interface

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

### Upload Academic Documents

1. Select a PDF using the sidebar uploader.
2. Click Upload & Index.
3. Wait for document processing.
4. Enter an academic question.
5. Review the generated answer.
6. Expand the Sources section to inspect references.

### Option 2: Manual Document Indexing

Create a `data` directory and place your academic PDF files inside it.

```text
data/
|-- subject-module-1.pdf
|-- subject-module-2.pdf
```

Run:

```bash
python store.py
```

The indexing pipeline extracts text, generates chunks and embeddings, and stores them in ChromaDB.

Previously indexed documents are skipped using SHA-256 document identification.

### Option 3: Terminal Question Answering

```bash
python ask.py
```

Enter questions directly in the terminal.

Type `exit`, `stop` or `quit` to close the application.

### Option 4: Hybrid Retrieval Only

```bash
python search.py
```

This mode displays retrieved chunks, source metadata, semantic similarity, BM25 scores and RRF scores without calling the Groq API.

## Example Questions

### Supported Academic Questions

- What is a neural network?
- Explain the multilayer perceptron.
- Explain the backpropagation algorithm.
- What is the role of hidden neurons?
- Explain momentum in backpropagation.
- What is the credit assignment problem?

Answers include source identifiers linked to retrieved document filenames and page numbers.

### Unsupported Question

Question:

```text
What is the capital of Japan?
```

Response:

```text
I don't know based on the provided notes.
```

The system rejects questions without sufficiently relevant retrieved information.

## Development Dataset

The current development knowledge base contains two Deep Learning academic PDF documents.

| Metric | Value |
|---|---:|
| Indexed PDF documents | 2 |
| Readable PDF pages | 46 |
| Indexed text chunks | 223 |
| Embedding dimensions | 384 |
| Chunk size | 500 characters |
| Chunk overlap | 50 characters |
| Maximum answer context chunks | 5 |

These values describe the development dataset and are not fixed application limits.

## Retrieval Evaluation

The retrieval system was evaluated using 15 questions, consisting of 10 academic questions and 5 off-topic questions.

### Evaluation Results

| Metric | Result |
|---|---:|
| Total evaluation questions | 15 |
| Passed questions | 15 |
| Failed questions | 0 |
| Overall pass rate | 100% |
| Retrieval decision accuracy | 100% |
| Academic question acceptance rate | 100% |
| Off-topic rejection rate | 100% |
| Module Hit Rate@5 | 100% |
| Module MRR@5 | 1.0000 |
| Average top-ranked cosine similarity | 0.6599 |
| Average retrieval latency | 0.5551 seconds |

### Reproduce the Evaluation

Index the corresponding development PDFs before running:

```bash
python evaluate_retrieval.py
```

The script generates:

```text
evaluation_results.json
```

The report contains individual retrieval results, source metadata, similarity scores and latency measurements.

### Evaluation Limitations

The reported results are based on a small development dataset.

Module Hit Rate@5 and Module MRR@5 measure expected document-module retrieval rather than exact passage relevance.

The evaluation does not establish 100% answer accuracy, factual correctness or generalization to unseen academic datasets.

Retrieval latency excludes Groq answer generation time.

## Automated Testing

The project includes 33 automated tests.

| Test Suite | Tests | Passed |
|---|---:|---:|
| Pipeline tests | 22 | 22 |
| API error handling tests | 11 | 11 |
| Total | 33 | 33 |

Latest combined test execution time: 4.647 seconds (local run after removing the legacy SDK).

### Test Coverage

- Hybrid retrieval.
- Top-K retrieval limits.
- Retrieval score structure.
- Unique chunk identifiers.
- Source metadata.
- SHA-256 document hashing.
- Relevance threshold validation.
- Off-topic retrieval rejection.
- Individual citation validation.
- Grouped citation validation.
- Invalid citation rejection.
- Structured prompt construction.
- Empty input validation.
- Missing API key handling.
- Unsupported-answer fallback.
- Successful answer generation.
- API retry integration.
- Network failures and timeouts.
- Rate limits.
- Authentication and permission failures.
- Server errors and invalid model errors.

### Run Pipeline Tests

```bash
python -m unittest test_pipeline -v
```

### Run API Tests

```bash
python -m unittest test_api -v
```

### Run the Complete Test Suite

```bash
python -m unittest test_pipeline test_api -v
```

Groq responses and API failures are mocked during automated testing.

Retrieval integration tests require the corresponding indexed academic PDFs and local embedding model.

## Security and Privacy

- API credentials are managed through environment variables.
- Uploaded PDFs and local vector databases are excluded from Git.
- SHA-256 hashes are used for document identification.
- Retrieved document content is treated as untrusted input.
- Generated numeric source identifiers are validated.
- API errors are presented using user-friendly messages.

Retrieved document excerpts and user questions are transmitted to the Groq API during answer generation.

Only upload documents that you have permission to process.

## Development Challenges

| Challenge | Solution |
|---|---|
| Incorrect PDF characters | Unicode normalization and targeted text cleaning |
| Duplicate document indexing | SHA-256 identification and incremental indexing |
| Weak semantic retrieval | BM25 and semantic hybrid retrieval |
| Irrelevant context | Cosine similarity filtering |
| Unsupported answers | Context-grounded system instructions |
| Invalid source identifiers | Citation validation |
| Temporary API failures | Bounded exponential backoff |
| Network timeouts | Exception handling |
| API authentication failures | User-friendly error responses |
| Limited performance measurements | Automated retrieval evaluation |

Additional development details are available in:

[TROUBLESHOOTING.md](TROUBLESHOOTING.md)

## Development Roadmap

- [x] Day 1 - Project setup and PDF extraction
- [x] Day 2 - Text chunking and preprocessing
- [x] Day 3 - Embedding generation
- [x] Day 4 - ChromaDB and semantic search
- [x] Day 5 - Initial LLM integration and citations
- [x] Day 6 - Streamlit web interface
- [x] Day 7 - Core pipeline testing and documentation
- [x] Day 8 - Dynamic PDF upload and indexing
- [x] Day 9 - Hybrid retrieval and reliability improvements
- [ ] Day 10 - Professional UI/UX improvements
- [ ] Day 11 - Final testing and optimization
- [ ] Day 12 - Deployment and portfolio preparation

## Current Limitations

- AI answer generation requires internet connectivity.
- Groq availability depends on service availability and API quotas.
- Scanned PDFs may require OCR support.
- Some PDF character-mapping issues remain.
- Retrieval quality depends on document content and question wording.
- Citation validation checks identifiers, not factual entailment.
- Grounded prompting does not eliminate hallucinations or prompt injection risks.
- BM25 indexes are rebuilt during retrieval, which may affect scalability.
- Document deletion and interrupted indexing recovery require improvement.
- Evaluation has been conducted on a limited development dataset.
- Chat history is session-based and does not survive a browser refresh.
- The application currently runs locally.

## Future Improvements

- Persistent SQLite conversation history and further UI improvements.
- Subject-wise document filtering.
- Document management and deletion.
- Conversation management and restoration across browser refreshes.
- OCR support for scanned documents.
- Passage-level retrieval evaluation.
- Answer faithfulness evaluation.
- Larger independent evaluation datasets.
- Retrieval caching and scalability improvements.
- Stronger prompt injection testing.
- Cloud deployment.

## Skills Demonstrated

- Python application development
- Artificial Intelligence and NLP
- Retrieval-Augmented Generation
- Large Language Model integration
- Vector embeddings
- Semantic information retrieval
- BM25 keyword search
- Reciprocal Rank Fusion
- Vector database management
- Prompt engineering
- API reliability engineering
- Automated software testing
- AI system evaluation
- Streamlit application development
- Git and GitHub
- Technical documentation

## Author

**Akash V R**

Artificial Intelligence and Machine Learning Student

GitHub: [vrakash804](https://github.com/vrakash804)

## Project Status

Under active development as an end-to-end AI engineering project focused on Retrieval-Augmented Generation, hybrid information retrieval and academic assistance.
