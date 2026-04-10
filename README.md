# Legal & Financial RAG Demo


A retrieval-augmented generation (RAG) system for question answering over legal and financial documents.  
This project was developed as part of an industrial project and focuses on building an end-to-end demo pipeline that supports document ingestion, semantic retrieval, reranking, grounded answer generation, and transparent citation tracing.

## Project Overview

Large language models can produce fluent answers, but they may hallucinate or rely on outdated knowledge when asked about domain-specific documents.  
This project addresses that limitation by combining:

- document parsing and chunking
- embedding-based retrieval
- vector search with Qdrant
- optional cross-encoder reranking
- grounded answer generation with citations

The current demo is designed for legal and financial document question answering and supports a transparent retrieval pipeline for inspection during live demonstrations.

## System Pipeline

The full pipeline is:

**PDF/Text Documents → Parsing → Chunking → Embedding → Vector Indexing → Retrieval → Reranking → LLM Answer Generation → Citations**

The system includes both a FastAPI backend and a Streamlit frontend.

## Main Features

- Section-aware chunking for legal and financial documents
- Embedding-based semantic retrieval
- Qdrant vector database integration
- Optional reranking with a cross-encoder
- Query expansion for improved retrieval recall
- Grounded answer generation using retrieved context only
- Transparent retrieval traces, final contexts, and citation previews
- Interactive Streamlit demo UI

## Repository Structure

```text
rag-system/
├── api/
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
├── ingest/
│   ├── __init__.py
│   ├── build_corpus.py
│   ├── chunk.py
│   └── parse_pdf.py
├── rag/
│   ├── __init__.py
│   ├── embedder.py
│   └── vector_store.py
├── ui/
│   ├── app.py
│   └── requirements.txt
├── data/
│   ├── raw_pdfs/
│   └── processed/
├── eval/
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```
## Core Components

### 1. Ingestion and Chunking

The ingestion pipeline parses source documents and converts them into chunked text units with metadata.
Chunking is section-aware and preserves useful citation fields such as:

* source ID
* title
* section title
* chunk ID
* character offsets

This helps improve both retrieval quality and answer traceability.

### 2. Embedding

The system uses Sentence Transformers for text embeddings.
The embedding model is configurable through environment variables.

Current design supports:

* `intfloat/e5-large-v2`
* other SentenceTransformer-compatible embedding models

For E5 models, query and passage prefixes are automatically handled.

### 3. Vector Retrieval

Embeddings are indexed in Qdrant and searched using cosine similarity.
The backend returns the top candidate chunks for each query and supports configurable retrieval depth.

### 4. Reranking

A cross-encoder reranker can be enabled to improve the final ordering of retrieved passages before answer generation.

### 5. Grounded Answer Generation

The answer generation step uses only the retrieved context.
The prompt explicitly instructs the language model to:

* avoid outside knowledge
* avoid unsupported claims
* return `"I don't know"` when evidence is insufficient
* cite supporting contexts

### 6. Demo UI

The Streamlit UI shows:

* user question
* grounded answer
* initial retrieval candidates
* final reranked contexts
* citation previews
* backend system information

This makes the system suitable for live academic or industrial demonstrations.

## Prerequisites

Before running the system, install the following:

- Git  
- Docker Desktop (make sure it is running before use)  
- Python 3.10+  
- Ollama (required for local LLM)

After installing Ollama, pull the model:

```bash
ollama pull qwen2.5:7b
```

## Requirements

Backend:
- fastapi
- qdrant-client
- sentence-transformers

Frontend:
- streamlit

### Language Model

The system supports two LLM options:

- **Local LLM (recommended for demo)**:  
  Ollama with `qwen2.5:7b`

- **API-based LLM (optional)**:  
  OpenAI (e.g. `gpt-4o-mini`)

The default configuration used in the final demo is:

> Ollama with qwen2.5:7b

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kewan0824/rag-system-demo.git
cd rag-system-demo
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Backend (API):

```bash
pip install -r api/requirements.txt
```

Frontend (UI):

```bash
pip install -r ui/requirements.txt
```

If running with Docker, dependencies will be installed automatically during build.


## Environment Variables

Create a local `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

### LLM Configuration

You can switch between local and API-based models:

**Option 1 — Local model (recommended):**

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_URL=http://localhost:11434
```

**Option 2 — OpenAI API:**

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

### Embedding & Retrieval

```env
EMBED_MODEL=intfloat/e5-large-v2
EMBED_BATCH_SIZE=16
EMBED_NORMALIZE=true

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=legal_finance_chunks
```

### Retrieval & Generation Settings

```env
USE_RERANKER=true
RERANK_MODEL=BAAI/bge-reranker-base

QUERY_EXPANSION=true
QUERY_EXPANSION_N=3

TOP_K=10
FINAL_K=5
MAX_CONTEXT_CHARS=2500
```

## Running with Docker (Recommended)

Start the full backend stack (Qdrant + API):

```bash
docker compose up --build
```

This will start:

* Qdrant vector database (port 6333)
* FastAPI backend (port 8000)

Make sure Docker Desktop is running before executing the command.



## Running Qdrant (Optional / Advanced)
This is useful if you only want to run the vector database separately for debugging or development.

If running locally:

```bash
docker compose up -d qdrant
```

If your Docker setup exposes Qdrant locally, make sure:

```env
QDRANT_URL=http://localhost:6333
```

If running inside Docker Compose service networking, `http://qdrant:6333` may be used instead.

## Data Preparation and Ingestion

Place source PDFs in the data folder, for example:

```text
data/raw_pdfs/
```

Then call the ingestion endpoint to:

1. parse PDFs into text
2. build a JSONL corpus
3. embed chunks
4. upsert them into Qdrant

## Running the Backend

Start the FastAPI app:

```bash
uvicorn api.app:app --reload --port 8000
```

Useful endpoints:

* `GET /healthz` — backend health check
* `GET /qdrant_count` — collection and model info
* `POST /ingest` — parse, chunk, embed, and index documents
* `POST /search` — retrieval only
* `POST /ask` — full RAG pipeline

## Running the Frontend

Start the Streamlit UI:

```bash
streamlit run ui/app.py
```

The frontend will connect to the backend at:

```text
http://localhost:8000
```

## Demo Workflow

A typical live demo can follow this sequence:

1. Open the UI
2. Show system information in the sidebar
3. Select or type a question
4. Run the query
5. Present the grounded answer
6. Inspect retrieved evidence, final contexts, and citations

This workflow highlights both answer quality and system transparency.


## Design Rationale

This project focuses on building a practical and explainable RAG demo rather than a production-scale deployment.

The main design priorities are:

* retrieval quality
* modular pipeline structure
* answer grounding
* citation transparency
* reproducible demo workflow

## Current Limitations

* The current corpus is relatively small and intended for demonstration
* Performance has not been optimised for large-scale production workloads
* OCR quality may vary across source PDFs
* Reranking improves result quality but may increase latency
* Final answer quality still depends on retrieval quality

## Future Improvements

Potential future extensions include:

* hybrid retrieval (BM25 + dense retrieval)
* domain-specific query rewriting
* improved table-aware parsing
* stronger evaluation harness
* Dockerised full-stack deployment
* company-specific terminology adaptation

## Notes for GitHub Upload

The following local files/folders should not be committed:

* `.venv/`
* `.env`
* `hf_cache/`
* `qdrant_storage/`

They can remain on the local machine for demo purposes, but should be excluded through `.gitignore`.

## Author

Ke Wan
Industrial Project — Legal & Financial RAG System

