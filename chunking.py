import json

from services.chunking_service import (
    create_chunks
)

with open(
    "documents.json",
    "r",
    encoding="utf-8"
) as f:

    documents = json.load(f)

print(
    "\nTOTAL DOCUMENTS:"
)

print(len(documents))

all_chunks = create_chunks(
    documents
)

print(
    "\nTOTAL CHUNKS:"
)

print(len(all_chunks))

if len(all_chunks) > 0:

    print(
        "\nSAMPLE CHUNK:\n"
    )

    print(
        all_chunks[0]["chunk"]
    )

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

print(
    "\nChunks saved successfully!"
)