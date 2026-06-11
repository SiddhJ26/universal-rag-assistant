import json

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

def create_chunks(documents):

    text_splitter = (
        RecursiveCharacterTextSplitter(

            chunk_size=1200,

            chunk_overlap=200,

            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )
    )

    all_chunks = []

    chunk_id = 0

    for doc in documents:

        url = doc["url"]

        content = doc["content"]

        chunks = text_splitter.split_text(
            content
        )

        for chunk in chunks:

            chunk = chunk.strip()

            if len(chunk) < 50:
                continue

            all_chunks.append({

                "id": chunk_id,

                "url": url,

                "chunk": chunk

            })

            chunk_id += 1

    return all_chunks