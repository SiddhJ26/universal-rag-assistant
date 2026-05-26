# Universal RAG-Based QA Assistant

An AI-powered Retrieval-Augmented Generation (RAG) system capable of:

- Crawling websites
- Extracting and chunking content
- Creating semantic embeddings
- Storing vectors using FAISS
- Answering questions using LLMs
- Supporting dynamic website ingestion

---

# Features

- Dynamic website crawling
- Semantic search using FAISS
- GPU-accelerated inference
- FastAPI backend
- Interactive frontend UI
- Streaming responses
- Metadata-aware retrieval

---

# Tech Stack

## Backend
- Python
- FastAPI
- FAISS
- Sentence Transformers
- Transformers
- BeautifulSoup

## Frontend
- HTML/CSS/JS (current)
- React frontend (in progress)

---

# Project Architecture

```text
User Question
↓
Retriever
↓
FAISS Vector Search
↓
Relevant Chunks
↓
LLM Generation
↓
Grounded Response
```

---

# Current Goals

- Universal website ingestion
- Recursive crawling
- Better retrieval grounding
- Streaming chat UI
- Source citations

---

# Run Locally

## Activate Environment

```bash
venv310\Scripts\activate
```

## Install Requirements

```bash
pip install -r requirements.txt
```

## Run Backend

```bash
uvicorn app:app --reload
```

## Open Frontend

```text
http://127.0.0.1:8000/ui
```

---

# Future Improvements

- Recursive multi-page crawling
- LangGraph agents
- Tool-calling support
- Multi-website knowledge bases
- Evaluation pipelines (RAGAS)

---

# Author

Siddh Jain