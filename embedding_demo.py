from sentence_transformers import SentenceTransformer
import numpy as np

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Example sentences
sentences = [
    "FastAPI is a Python backend framework",
    "React is used for frontend development",
    "Machine learning uses data to train models",
    "Football is a popular sport"
]

# Convert sentences into embeddings
embeddings = model.encode(sentences)

# Print embedding information
for i, sentence in enumerate(sentences):
    print(f"\nSentence: {sentence}")
    print(f"Embedding length: {len(embeddings[i])}")
    print(f"First 5 values: {embeddings[i][:5]}")

from sklearn.metrics.pairwise import cosine_similarity

# User query
query = "Which Python framework is good for APIs?"

# Convert query into embedding
query_embedding = model.encode([query])

# Compare query with all sentence embeddings
similarities = cosine_similarity(query_embedding, embeddings)

print("\n\nQuery:", query)

# Print similarity scores
for i, score in enumerate(similarities[0]):
    print(f"\nSentence: {sentences[i]}")
    print(f"Similarity Score: {score}")

    # Find best matching sentence
best_match_index = np.argmax(similarities)

print("\n\nBEST MATCH:")
print(sentences[best_match_index])