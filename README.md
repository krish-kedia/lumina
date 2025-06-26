# ✨ Lumina — AI Document Intelligence

> **Lumina** is an open-source RAG (Retrieval-Augmented Generation) platform that lets you upload your own documents and instantly search, explore, and have multi-turn conversations with them using state-of-the-art AI.

## Features

- 📤 **Upload any PDF or CSV** — drag-and-drop via the UI or use the CLI
- 🔍 **Semantic search** across all documents using FAISS + Cohere embeddings
- 🏆 **Contextual reranking** via Cohere Rerank for higher-quality results
- 💬 **Multi-turn document chat** with history-aware retrieval (LangChain RAG chain)
- ⚡ **Incremental indexing** — new uploads are added to the existing index without re-processing everything
- 🧠 **Automatic document classification** and keyword extraction (TF-IDF + SVM)
- 🐳 **Docker-ready** — run both API and UI with a single command

## Architecture

```
User Upload / data/ folder
        │
        ▼
  Document Ingestion (PDF / CSV)
        │
  Text Chunking (RecursiveCharacterTextSplitter)
        │
  Cohere Embeddings  ──► FAISS Index (global + per-doc)
                                │
                    ┌───────────┴───────────┐
                    │                       │
             /search endpoint        /select → /message
          (MMR retrieval +         (History-aware RAG chain
           Cohere Rerank)           with GPT-OSS-120B LLM)
                    │                       │
             Streamlit UI ◄────────────────┘
```

## Tech Stack

| Layer | Technology |
|-------|------------|
| LLM | GPT-OSS-120B via [Fireworks AI](https://fireworks.ai) |
| Embeddings | Cohere `embed-english-light-v3.0` |
| Reranking | Cohere Rerank `rerank-english-v3.0` |
| Vector Store | FAISS (local, persistent) |
| Orchestration | LangChain |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Containerization | Docker Compose |

## Project Structure

```
├── app.py                    # Streamlit UI entry point
├── ingest.py                 # CLI for document ingestion
├── logging_config.py         # Centralised logging setup
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example              # Template for API keys
│
├── src/
│   ├── main.py               # FastAPI backend entry point
│   ├── chains/
│   │   ├── config.py         # Model names & prompt templates
│   │   └── document_qa_chain.py  # History-aware RAG chain
│   ├── retriever/
│   │   ├── config.py         # Retriever & embedding constants
│   │   ├── initialise.py     # FAISS index creation & incremental ingest
│   │   ├── create_retriever.py   # MMR retriever + Cohere Rerank
│   │   └── load_vectors.py   # Per-document FAISS index loader
│   ├── models/
│   │   └── rag_models.py     # Pydantic request/response schemas
│   └── utils/
│       └── documentInfo.py   # TF-IDF keyword extraction & SVM classification
│
├── data/                     # Uploaded documents (git-ignored)
├── faiss_index_store/        # Global FAISS index (git-ignored)
├── single_docs/              # Per-document FAISS indexes (git-ignored)
└── embeddings_store.pkl      # Pickled document chunks (git-ignored)
```

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/krish-kedia/lumina.git
cd lumina
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys
```

| Variable | Where to get it |
|----------|-----------------|
| `FIREWORKS_API_KEY` | [fireworks.ai](https://fireworks.ai) |
| `COHERE_API_KEY` | [cohere.com](https://cohere.com) |

### 3. Add documents

Place your PDF or CSV files in a `data/` folder at the project root, then run:

```bash
python ingest.py
```

Or skip this step — the app will auto-ingest on first startup if no index exists.

### 4. Run

```bash
# Terminal 1 — API (port 8000)
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — UI (port 8501)
streamlit run app.py
```

### Or use Docker

```bash
cp .env.example .env   # Fill in your keys first
docker-compose up --build
# API → http://localhost:8000
# UI  → http://localhost:8501
```

## Document Ingestion CLI

```bash
# Ingest all docs in data/ (skips if index already exists)
python ingest.py

# Force a full re-index
python ingest.py --force

# Add a single new document without re-processing everything
python ingest.py --file ./my_report.pdf
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/healthcheck` | Service health check |
| `POST` | `/search` | Semantic search across all documents |
| `POST` | `/upload` | Upload and index a new PDF/CSV |
| `POST` | `/select` | Select a document and open a chat session |
| `POST` | `/message` | Send a chat message within a session |

Full interactive docs available at `http://localhost:8000/docs` (Swagger UI).

## Author

- [@krish-kedia](https://github.com/krish-kedia)
