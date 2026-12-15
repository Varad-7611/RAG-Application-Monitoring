# RAG-Application-Monitoring

A document question-answering application that combines retrieval-augmented generation (RAG) with LangSmith observability. Upload PDF or TXT files, retrieve relevant passages for a question, and generate a context-grounded answer with Groq. LangSmith records the RAG runs, model usage, latency, and document chunk counts.

## Features

- Upload multiple PDF and TXT documents in a Streamlit interface.
- Extract PDF text with PyPDF2 and use Unstructured as a fallback when little text is extracted.
- Split extracted text into chunks of 800 characters with 150-character overlap.
- Create embeddings with `sentence-transformers/all-MiniLM-L6-v2` and store them in ChromaDB.
- Retrieve the five most relevant chunks for a question.
- Generate answers with Groq's `openai/gpt-oss-20b` model by default.
- Keep answers grounded in retrieved document context; respond "I don't know" when the context does not contain the answer.
- Show per-file chunk counts in the app and record a `Document chunk counts` run in LangSmith.
- Add document-count and total-chunk metadata to later question-answering traces.

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT upload] --> B[Text extraction]
    B --> C[Chunking]
    C --> D[MiniLM embeddings]
    D --> E[ChromaDB]
    F[User question] --> G[Retrieve top 5 chunks]
    E --> G
    G --> H[Context-grounded prompt]
    H --> I[Groq ChatGroq model]
    I --> J[Answer in Streamlit]
    C --> K[LangSmith chunk-count trace]
    G --> L[LangSmith RAG trace]
    I --> L
```

### Request flow

1. Upload PDF or TXT documents and select **Process Documents**.
2. The app extracts text, splits readable files into chunks, and reports the number of chunks per file.
3. MiniLM creates embeddings, which are saved to the local `chroma_db/` vector store.
4. Ask a question. ChromaDB retrieves the five closest chunks.
5. The Groq model answers using the retrieved context.
6. LangSmith records the chunk-count run and the RAG/model trace in the configured project.

## Technology

| Component | Technology |
| --- | --- |
| User interface | Streamlit |
| RAG orchestration | LangChain |
| Chat model | Groq `openai/gpt-oss-20b` (configurable) |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| PDF extraction | PyPDF2, with Unstructured fallback |
| Observability | LangSmith |

## Getting started

### Requirements

- Python 3.10 or later
- A Groq API key
- A LangSmith API key to view traces (optional for running the RAG app)

### Install

Clone the repository and install its dependencies:

```powershell
git clone <repository-url>
cd RAG-Application-Monitoring
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the virtual environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Configure environment

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-20b

LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=RAG-Application-Monitoring
```

`GROQ_MODEL` is optional; the default is `openai/gpt-oss-20b`. Set `LANGSMITH_ENDPOINT` only if your LangSmith workspace uses a non-default regional endpoint. The app also accepts the legacy `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_ENDPOINT`, `LANGCHAIN_PROJECT`, and `LANGCHAIN_PROJECT_NAME` settings.

Keep `.env` private and never commit API keys. The repository's `.gitignore` excludes `.env`.

### Run

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, upload documents, process them, and ask a question.

## LangSmith monitoring

With tracing enabled, LangSmith records:

- **Document chunk counts**: a separate run containing each uploaded filename, its chunk count and processing status, plus the total number of chunks. It does not include document text.
- **RAG question runs**: the question-answering chain, including retrieved context, model output, latency and available token/cost metrics. The chat trace metadata also contains the number of documents and total chunks used.

In LangSmith, open the project configured by `LANGSMITH_PROJECT` (or `LANGCHAIN_PROJECT_NAME` for the legacy setting), then review **Tracing**. Chunk-count traces are named **Document chunk counts**.

> **Privacy:** Chat traces can contain user questions and retrieved document passages. Only enable tracing for documents and queries you are permitted to send to LangSmith. The chunk-count trace itself records filenames and counts, not document contents.

## Screenshots

### LangSmith trace overview

The trace list shows the RAG runs and the separate chunk-count run.

<img width="1889" height="523" alt="Screenshot 2026-12-15 191052" src="https://github.com/user-attachments/assets/25e4410d-aa9a-492c-88a1-3995a5c2fc87" />


### RAG run details

The trace tree shows retrieval, prompt construction, and the Groq model invocation.

<img width="1269" height="467" alt="Screenshot 2026-12-15 191203" src="https://github.com/user-attachments/assets/d84ff93f-9894-4ab6-90cd-b61409246848" />


### Chunk metadata

The trace metadata includes the number of documents and total chunks used for the question.

<img width="1919" height="893" alt="Screenshot 2026-12-15 194520" src="https://github.com/user-attachments/assets/905f1121-5e7c-42a9-b7d1-34ba94ab0e9c" />


### Monitoring summary

The dashboard summary illustrates trace counts, latency, token usage/cost, and chunking information.

<img width="1886" height="896" alt="Screenshot 2026-12-15 200455" src="https://github.com/user-attachments/assets/61753ea7-2164-47aa-a4ae-aefbc5e5737d" />


### Cost and token dashboard

LangSmith's **Cost & Tokens** view summarizes total and per-trace cost, along with output-token usage over time.

<img width="1329" height="881" alt="Screenshot 2026-12-15 200953" src="https://github.com/user-attachments/assets/4c947fad-3c59-4ce7-9f6d-378d617391c6" />


## Project structure

```text
RAG-Application-Monitoring/
├── app.py                 # Streamlit UI, document processing, and tracing setup
├── backend.py             # Extraction, chunking, vector store, and Groq RAG chain
├── requirements.txt       # Python dependencies
├── screenshots/           # LangSmith screenshots used in this README
└── chroma_db/              # Local persistent vector store (created by the app)
```

## Limitations

- Answers depend on the content and quality of the uploaded documents.
- Scanned PDFs may need OCR support provided by the Unstructured fallback and its installed system dependencies.
- Groq model availability, rate limits, and pricing depend on the Groq account.
- ChromaDB is persisted locally in `chroma_db/`; deployers should choose an appropriate persistent storage strategy.
