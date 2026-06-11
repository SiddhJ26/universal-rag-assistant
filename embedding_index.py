import json
import faiss

from services.embedding_service import (
    build_faiss_index
)

with open(
    "chunks.json",
    "r",
    encoding="utf-8"
) as f:

    chunks = json.load(f)

print(
    "TOTAL CHUNKS:"
)

print(
    len(chunks)
)

index = build_faiss_index(
    chunks
)

faiss.write_index(
    index,
    "faiss.index"
)

print(
    "\nFAISS index saved!"
)