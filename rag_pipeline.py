from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import numpy as np

document = """
FastAPI is a modern Python web framework used for building APIs.

React is a JavaScript library used for frontend development.

Machine learning is a field of artificial intelligence that trains models using data.

Docker helps developers containerize applications.

PostgreSQL is a relational database management system.

Vector databases store embeddings for semantic retrieval.

LangChain helps developers build LLM-powered applications.

Retrieval-Augmented Generation (RAG) is an AI architecture that retrieves relevant information from external documents using embeddings and vector search before sending that information to a language model to generate grounded answers.
"""
chunks=document.split("\n\n")
# Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
# Generate embeddings for chunks
chunk_embeddings = embedding_model.encode(chunks)       

generator=pipeline(
    "text-generation", 
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

print("RAG System Started!")
print("Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break
        # Convert question into embedding
    query_embedding = embedding_model.encode([query])
        # Compare query with chunk embeddings
    similarities = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )
        # Retrieve top 2 chunks
    top_k = 2

    top_indices = np.argsort(similarities[0])[-top_k:][::-1]
    print("\nSimilarity Scores:\n")

    for i, score in enumerate(similarities[0]):
        print(f"Chunk {i}: {score}")
        print(chunks[i])
        print("-" * 50)
    retrieved_chunks = []

    for idx in top_indices:
        retrieved_chunks.append(chunks[idx])
        # Combine retrieved chunks
    context = "\n".join(retrieved_chunks)
        # Create grounded prompt
    prompt = f"""
    You are a helpful AI assistant.

    Answer ONLY using the provided context.

    If the answer is not found in context, say:
    "I could not find that information in the provided context."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

        # Generate response
    response = generator(
        prompt,
        max_new_tokens=120,
        temperature=0.1,
        do_sample=True
    )
    generated_text = response[0]["generated_text"]

    final_answer = generated_text.split("Answer:")[-1]
    print("\nRetrieved Context:\n")
    print(context)

    print("\nAI Answer:\n")
    print(final_answer.strip())

    print("\n" + "=" * 60)