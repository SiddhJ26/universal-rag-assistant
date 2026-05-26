document = """
FastAPI is a modern Python web framework used for building APIs.

React is a JavaScript library for frontend development.

Machine learning is a field of artificial intelligence that trains models using data.

Docker helps developers containerize applications.

PostgreSQL is a powerful relational database system.

Vector databases store embeddings for semantic search.

LangChain helps developers build LLM-powered applications.

Retrieval-Augmented Generation combines retrieval with language models.
"""
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')
# Split document into chunks
chunks = document.split("\n\n")

print("CHUNKS:\n")

for i, chunk in enumerate(chunks):
    print(f"Chunk {i}:")
    print(chunk)
    print("-" * 50)

# Generate embeddings for chunks
chunk_embeddings = model.encode(chunks)

print("\nGenerated embeddings successfully!")
print(f"Number of chunks: {len(chunk_embeddings)}")
# User question
query = input("\nAsk a question: ")
# Convert query into embedding
query_embedding = model.encode([query])

from sklearn.metrics.pairwise import cosine_similarity

# Compare query with chunk embeddings
similarities = cosine_similarity(query_embedding, chunk_embeddings)

import numpy as np

# Find best chunk
# Get top 3 matching chunks
top_k = 3

top_indices = np.argsort(similarities[0])[-top_k:][::-1]

print("\nTOP MATCHING CHUNKS:\n")

for idx in top_indices:
    print(chunks[idx])
    print(f"\nSimilarity Score: {similarities[0][idx]}")
    print("-" * 50)
