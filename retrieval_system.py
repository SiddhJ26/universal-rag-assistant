import json
import faiss
import numpy as np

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


# -----------------------------------
# LOAD FAISS INDEX
# -----------------------------------

index = faiss.read_index(
    "faiss.index"
)


# -----------------------------------
# LOAD EMBEDDING MODEL
# -----------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cuda"
)


# -----------------------------------
# RETRIEVAL FUNCTION
# -----------------------------------

def retrieve(query, top_k=3):

    # Embed query

    query_embedding = model.encode(
        [query]
    )

    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    # Search FAISS

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    # Retrieve matching chunks

    for idx in indices[0]:

        chunk_data = chunks[idx]

        results.append({

            "url": chunk_data["url"],

            "chunk": chunk_data["chunk"]

        })

    return results


# -----------------------------------
# TEST
# -----------------------------------

if __name__ == "__main__":

    query = input(
        "\nAsk a question: "
    )

    results = retrieve(query)

    print("\nTOP RESULTS:\n")

    for i, result in enumerate(results):

        print(f"Result {i+1}")

        print("\nSOURCE:")
        print(result["url"])

        print("\nCHUNK:")
        print(result["chunk"])

        print("\n" + "-"*80)