import json

# -----------------------------------
# LOAD DOCUMENTS
# -----------------------------------

with open("documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

print("TOTAL DOCUMENTS:")
print(len(documents))

# -----------------------------------
# CHUNKING FUNCTION
# -----------------------------------

def chunk_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        # Clean whitespace
        chunk = chunk.strip()

        # Keep meaningful chunks only
        if len(chunk) > 50:
            chunks.append(chunk)

        # Move with overlap
        start += chunk_size - overlap

    return chunks

# -----------------------------------
# CREATE ALL CHUNKS
# -----------------------------------

all_chunks = []

chunk_id = 0

for doc in documents:

    url = doc["url"]

    content = doc["content"]

    # Generate chunks
    chunks = chunk_text(content)

    for chunk in chunks:

        all_chunks.append({
            "id": chunk_id,
            "url": url,
            "chunk": chunk
        })

        chunk_id += 1

# -----------------------------------
# PRINT STATS
# -----------------------------------

print("\nTOTAL CHUNKS:")
print(len(all_chunks))

# -----------------------------------
# SHOW SAMPLE CHUNK
# -----------------------------------

print("\nSAMPLE CHUNK:\n")

print(all_chunks[0]["chunk"])

# -----------------------------------
# SAVE CHUNKS
# -----------------------------------

with open("chunks.json", "w", encoding="utf-8") as f:

    json.dump(
        all_chunks,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nChunks saved successfully!")