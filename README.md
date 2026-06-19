# Universal RAG-Based Learning Assistant

A Retrieval-Augmented Generation (RAG) platform that crawls websites, builds searchable knowledge bases, and answers user questions using hybrid retrieval, reranking, and Large Language Models.

The system supports dynamic website ingestion, multi-website knowledge management, typo correction, semantic search, source-grounded responses, and LLM-powered answer generation with fallback support.

---

# Features

## Knowledge Base Creation

* Dynamic website crawling and ingestion
* Multi-page recursive crawling
* Intelligent content extraction and cleaning
* Automatic document chunking
* Metadata preservation
* Multi-website support

## Retrieval Pipeline

* Semantic Retrieval using FAISS
* Keyword Retrieval using BM25
* Hybrid Retrieval (FAISS + BM25)
* Reciprocal Rank Fusion (RRF)
* CrossEncoder reranking
* Source-aware retrieval

## Question Answering

* Gemini-powered answer generation
* Local LLM fallback (Qwen 2.5 3B)
* Streaming responses
* Context-grounded answers
* Source attribution
* Multi-turn conversations
* False-premise detection
* Out-of-scope question handling

## Query Understanding

* Typo correction using RapidFuzz
* Website-specific vocabulary generation
* Query normalization
* Robust handling of misspelled queries

## Performance Monitoring

* Retrieval latency tracking
* Generation latency tracking
* End-to-end response latency measurement
* Retrieval pipeline diagnostics

---

# Tech Stack

## Backend

* Python
* FastAPI
* SQLite
* FAISS
* Rank-BM25
* BeautifulSoup
* Requests
* RapidFuzz

## Embedding Models

* BAAI/bge-base-en-v1.5

## Reranking

* CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2)

## LLMs

### Primary

* Gemini 2.5 Flash

### Fallback

* Qwen 2.5 3B Instruct (4-bit Quantized)

## Frontend

* HTML
* CSS
* JavaScript

---

# System Architecture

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
SQLite Storage
+
FAISS Index

User Query
↓
Typo Correction
↓
Embedding Generation
↓
FAISS Retrieval
+
BM25 Retrieval
↓
Reciprocal Rank Fusion (RRF)
↓
CrossEncoder Reranking
↓
Top Relevant Chunks
↓
Gemini 2.5 Flash
↓
Grounded Response + Sources

Fallback Path:

Gemini Failure
↓
Local Qwen Model
↓
Response Generation

---

# Retrieval Pipeline

### Dense Retrieval

* FAISS Vector Search
* Semantic similarity matching

### Sparse Retrieval

* BM25 keyword search
* Exact term matching

### Fusion

* Reciprocal Rank Fusion (RRF)
* Combines dense and sparse retrieval scores

### Reranking

* CrossEncoder reranking
* Improved relevance ordering

---

# Performance Metrics

Evaluation conducted using:

* Direct Retrieval Questions
* Multi-Hop Reasoning Questions
* Query Variation Tests
* False-Premise Questions
* Out-of-Scope Questions
* Prompt Injection Tests
* Typo Robustness Tests

### Observed Performance

* Average Retrieval Latency: ~0.4 seconds
* Average Gemini Generation Latency: ~2.8 seconds
* Average End-to-End Response Time: ~3.5 seconds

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

## Configure Environment Variables

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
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

# Future Improvements

* LangGraph Agent Workflows
* RAGAS Evaluation Pipeline
* Query Expansion and Rewriting
* Adaptive Retrieval Strategies
* Multi-modal Document Ingestion
* PDF and DOCX Support
* React Frontend
* User Authentication
* Analytics Dashboard

---

# Author

**Siddh Jain**
