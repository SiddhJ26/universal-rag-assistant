import json
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# -----------------------------------
# LOAD CHUNKS
# -----------------------------------

with open(
    "chunks.json",
    "r",
    encoding="utf-8"
) as f:

    chunks = json.load(f)

print("TOTAL CHUNKS:")
print(len(chunks))


# -----------------------------------
# LOAD EMBEDDING MODEL
# -----------------------------------

model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5",
    device="cuda"
)


# -----------------------------------
# EXTRACT TEXTS
# -----------------------------------

chunk_texts = []

for chunk in chunks:

    chunk_texts.append(
        chunk["chunk"]
    )


# -----------------------------------
# GENERATE EMBEDDINGS
# -----------------------------------

print("\nGenerating embeddings...")

embeddings = model.encode(
    chunk_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

print(
    "\nEmbeddings generated!"
)


# -----------------------------------
# CONVERT TO NUMPY
# -----------------------------------

embeddings = np.array(
    embeddings,
    dtype="float32"
)


# -----------------------------------
# CREATE FAISS INDEX
# -----------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)

print(
    f"\nFAISS index contains {index.ntotal} vectors"
)


# -----------------------------------
# SAVE FAISS INDEX
# -----------------------------------

faiss.write_index(
    index,
    "faiss.index"
)

print(
    "\nFAISS index saved!"
)