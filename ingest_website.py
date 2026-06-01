import subprocess
import sys


python_executable = sys.executable


print("\nSTEP 1: Crawling website...\n")

subprocess.run([
    python_executable,
    "crawler.py"
])


print("\nSTEP 2: Chunking text...\n")

subprocess.run([
    python_executable,
    "chunking.py"
])


print("\nSTEP 3: Generating embeddings...\n")

subprocess.run([
    python_executable,
    "embedding_index.py"
])


print(
    "\nWebsite ingestion completed successfully!"
)