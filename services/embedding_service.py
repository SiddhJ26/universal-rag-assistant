from sentence_transformers import (
    SentenceTransformer
)

import numpy as np
import faiss

model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5",
    device="cuda"
)

def build_faiss_index(
    chunks
):

    chunk_texts = []

    for chunk in chunks:

        chunk_texts.append(
            chunk["chunk"]
        )

    print(
        "\nGenerating embeddings..."
    )

    embeddings = model.encode(

        chunk_texts,

        normalize_embeddings=True,

        show_progress_bar=True
    )

    embeddings = np.array(

        embeddings,

        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(
        embeddings
    )

    print(
        f"\nFAISS index contains {index.ntotal} vectors"
    )

    return index