import json
from sentence_transformers import SentenceTransformer
# Load chunks
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("TOTAL CHUNKS:")
print(len(chunks))
# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')
# Extract text only
chunk_texts = []

for chunk in chunks:
    chunk_texts.append(chunk["chunk"])

# Generate embeddings for chunks
print("\nGenerating embeddings...")

embeddings = model.encode(chunk_texts)

print("Embeddings generated successfully!")
for i, chunk in enumerate(chunks):

    chunk["embedding"] = embeddings[i].tolist()

with open("vector_index.json", "w", encoding="utf-8") as f:

    json.dump(
        chunks,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nVector index saved successfully!")