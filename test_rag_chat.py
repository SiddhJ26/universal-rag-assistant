import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load index
index = faiss.read_index("faiss_index.bin")

with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

# Test off-topic query
query = "what is fortnite"
query_embedding = embedding_model.encode([query])
query_embedding = np.array(query_embedding, dtype=np.float32)

distances, indices = index.search(query_embedding, 3)
retrieved_chunks = []
for idx in indices[0]:
    retrieved_chunks.append(metadata[idx]["chunk"])

context = "\n\n".join(retrieved_chunks)

messages = [
    {
        "role": "system",
        "content": (
            "You are a factual AI assistant.\n\n"
            "Rules:\n"
            "1. Answer ONLY from the provided context.\n"
            "2. NEVER make up names, facts, or information.\n"
            "3. If the answer is not explicitly present in the context, "
            "respond EXACTLY with:\n"
            "\"I could not find that information in the documentation.\""
        )
    },
    {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion:\n{query}"
    }
]

formatted_prompt = generator.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print("\n--- Running pipeline for Fortnite ---")
response = generator(
    formatted_prompt,
    max_new_tokens=150,
    temperature=0.1,
    do_sample=True,
    return_full_text=False
)
print("Raw Response:", repr(response[0]["generated_text"]))

# Test on-topic query
query = "what is fast api"
query_embedding = embedding_model.encode([query])
query_embedding = np.array(query_embedding, dtype=np.float32)

distances, indices = index.search(query_embedding, 3)
retrieved_chunks = []
for idx in indices[0]:
    retrieved_chunks.append(metadata[idx]["chunk"])

context = "\n\n".join(retrieved_chunks)

messages = [
    {
        "role": "system",
        "content": (
            "You are a factual AI assistant.\n\n"
            "Rules:\n"
            "1. Answer ONLY from the provided context.\n"
            "2. NEVER make up names, facts, or information.\n"
            "3. If the answer is not explicitly present in the context, "
            "respond EXACTLY with:\n"
            "\"I could not find that information in the documentation.\""
        )
    },
    {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion:\n{query}"
    }
]

formatted_prompt = generator.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print("\n--- Running pipeline for FastAPI ---")
response = generator(
    formatted_prompt,
    max_new_tokens=150,
    temperature=0.1,
    do_sample=True,
    return_full_text=False
)
print("Raw Response:", repr(response[0]["generated_text"]))
