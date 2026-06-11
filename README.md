# Universal RAG-Based Learning Assistant

A Retrieval-Augmented Generation (RAG) system that can crawl websites, build searchable knowledge bases, and answer questions using hybrid retrieval and large language models.

The system supports dynamic website ingestion, multi-website knowledge management, semantic search, reranking, and grounded answer generation with source citations.

---

# Features

* Dynamic website crawling and ingestion
* Multi-page recursive crawling
* Intelligent content extraction and cleaning
* Chunking with metadata preservation
* Semantic search using FAISS
* Keyword search using BM25
* Hybrid Retrieval (FAISS + BM25)
* Reciprocal Rank Fusion (RRF)
* CrossEncoder reranking
* Multi-website knowledge bases
* SQLite-based website management
* Source-grounded responses
* Streaming answer generation
* FastAPI backend
* Interactive frontend interface
* GPU-accelerated embedding and reranking

---

# Tech Stack

## Backend

* Python
* FastAPI
* SQLite
* FAISS
* rank-bm25
* Sentence Transformers (BAAI/bge-base-en-v1.5)
* CrossEncoder (ms-marco-MiniLM-L-6-v2)
* Transformers
* BeautifulSoup
* Requests

## Retrieval Pipeline

* Dense Retrieval (FAISS)
* Sparse Retrieval (BM25)
* Reciprocal Rank Fusion (RRF)
* CrossEncoder Reranking

## Frontend

* HTML
* CSS
* JavaScript

---

# System Architecture

```text
Website URL
    ↓
Crawler
    ↓
Content Extraction
    ↓
Chunking
    ↓
Embedding Generation
    ↓
SQLite + FAISS Storage

User Query
    ↓
Hybrid Retrieval
(FAISS + BM25)
    ↓
Reciprocal Rank Fusion
    ↓
CrossEncoder Reranking
    ↓
Top Relevant Chunks
    ↓
LLM Generation
    ↓
Grounded Response + Sources
```

---

# Key Capabilities

## Website Ingestion

* Crawl and index external websites
* Build independent knowledge bases
* Store chunks and metadata in SQLite
* Generate website-specific FAISS indexes

## Retrieval

* Hybrid retrieval combining semantic and keyword search
* RRF-based result fusion
* CrossEncoder reranking for improved relevance
* Metadata-aware retrieval

## Question Answering

* Grounded responses using retrieved context
* Source attribution
* Multi-turn conversations
* Streaming responses

---

# Running Locally

## Activate Environment

```bash
venv310\Scripts\activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Start Backend

```bash
uvicorn main:app --reload
```

## Open Application

```text
http://127.0.0.1:8000/ui
```

---

# Evaluation

The system is evaluated using:

* Fact Retrieval Questions
* Multi-hop Questions
* False-Premise Questions
* Time-Sensitive Questions
* Unanswerable Questions
* Retrieval Faithfulness Tests

---

# Future Improvements

* Gemini/OpenAI integration
* LangGraph agents
* Query rewriting and typo correction
* Advanced chunking strategies
* RAGAS evaluation pipeline
* Multi-modal document ingestion
* React frontend

---

# Author

Siddh Jain
