import json
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

# Load chunks
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("TOTAL CHUNKS:")
print(len(chunks))

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_texts = []

for chunk in chunks:
    chunk_texts.append(chunk["chunk"])

print("\nGenerating embeddings...")

embeddings = model.encode(chunk_texts)

print("Embeddings generated!")
embeddings = np.array(
    embeddings,
    dtype=np.float32
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("\nFAISS index created successfully!")
faiss.write_index(index, "faiss_index.bin")

print("\nFAISS index saved!")
with open("metadata.json", "w", encoding="utf-8") as f:

    json.dump(
        chunks,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nMetadata saved!")