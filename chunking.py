import json

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

# -----------------------------------
# LOAD DOCUMENTS
# -----------------------------------

with open(
    "documents.json",
    "r",
    encoding="utf-8"
) as f:

    documents = json.load(f)

print("\nTOTAL DOCUMENTS:")
print(len(documents))


# -----------------------------------
# TEXT SPLITTER
# -----------------------------------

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


# -----------------------------------
# CREATE CHUNKS
# -----------------------------------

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


# -----------------------------------
# STATS
# -----------------------------------

print("\nTOTAL CHUNKS:")
print(len(all_chunks))

print("\nSAMPLE CHUNK:\n")

if len(all_chunks) > 0:

    print(all_chunks[0]["chunk"])

else:

    print("No chunks generated!")


# -----------------------------------
# SAVE CHUNKS
# -----------------------------------

with open(
    "chunks.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(

        all_chunks,

        f,

        indent=2,

        ensure_ascii=False
    )

print("\nChunks saved successfully!")