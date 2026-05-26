import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load FAISS vector database
index = faiss.read_index("faiss_index.bin")

print("FAISS index loaded!")

# Load metadata
with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Metadata loaded!")
# Load embedding model
embedding_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)
# Load local LLM
generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)
print("\nRAG Chatbot Started!")
print("Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break
        # Convert query to embedding
    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )
        # Search vector DB
    top_k = 3

    distances, indices = index.search(
        query_embedding,
        top_k
    )
    retrieved_chunks = []

    retrieved_sources = []

    for idx in indices[0]:

        chunk_data = metadata[idx]

        retrieved_chunks.append(
            chunk_data["chunk"]
        )

        retrieved_sources.append(
            chunk_data["url"]
        )

    context = "\n\n".join(retrieved_chunks)
    prompt = f"""
    You are a helpful AI assistant.

    Answer the question ONLY using the provided context.

    If the answer is not found in the context,
    say:
    "I could not find that information."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """
    response = generator(
        prompt,
        max_new_tokens=300,
        temperature=0.1,
        do_sample=True,
        return_full_text=False
    )
    answer = response[0]["generated_text"]
    print("\nAI Answer:\n")
    print(answer)

    print("\nSources:\n")

    for source in set(retrieved_sources):
        print(source)

    print("\n" + "=" * 60)    