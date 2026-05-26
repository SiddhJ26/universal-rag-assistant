import json
import faiss
import numpy as np
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
import torch

# -----------------------------------
# LOAD APP
# -----------------------------------

app = FastAPI()

# -----------------------------------
# CORS MIDDLEWARE
# -----------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------
# SERVE FRONTEND
# -----------------------------------

frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")

@app.get("/ui")
def serve_ui():
    return FileResponse(os.path.join(frontend_dir, "index.html"))

# -----------------------------------
# LOAD FAISS INDEX
# -----------------------------------

index = faiss.read_index("faiss_index.bin")

# -----------------------------------
# LOAD METADATA
# -----------------------------------

with open("metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

# -----------------------------------
# LOAD EMBEDDING MODEL
# -----------------------------------

embedding_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

# -----------------------------------
# LOAD LOCAL LLM
# -----------------------------------

# -----------------------------------
# LOAD LOCAL LLM
# -----------------------------------

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

torch.set_num_threads(4)

# -----------------------------------
# REQUEST MODEL
# -----------------------------------

class QuestionRequest(BaseModel):
    question: str
    history: list = []

# -----------------------------------
# HEALTH ENDPOINT
# -----------------------------------

@app.get("/")
def home():

    return {
        "message": "RAG API is running"
    }

# -----------------------------------
# ASK ENDPOINT
# -----------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    query = request.question
    history = request.history
    # Embed question
    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    # Search FAISS
    top_k = 3

    distances, indices = index.search(
        query_embedding,
        top_k
    )
    best_distance = distances[0][0]

    print("\nBEST DISTANCE:", best_distance)
    # Hallucination protection
    if best_distance > 1.5:
        return {
            "question": query,
            "answer": "I could not find that information in the documentation.",
            "sources": []
        }

    # Retrieve chunks
    retrieved_chunks = []

    retrieved_sources = []

    for idx in indices[0]:

        chunk_data = metadata[idx]

        retrieved_chunks.append(
            chunk_data["chunk"]
        )

        retrieved_sources.append(
            chunk_data["url"]
        )

    # Create context
    context = "\n\n".join(retrieved_chunks)
    history_text = ""

    for message in history:
        role = message["role"]
        content = message["content"]
        history_text += f"{role}: {content}\n"
    # Grounded prompt
    prompt = f"""
    <|system|>
    You are a factual RAG assistant.

    Rules:
    - Answer ONLY from the provided context.
    - If answer is not in context, say:
    "I could not find that information in the documentation."
    - Keep answers short and factual.

    Context:
    {context}

    <|user|>
    {query}

    <|assistant|>
    """

    # Generate answer
    # Generate answer

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to("cuda")

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    return {
        "question": query,
        "answer": answer,
        "sources": list(set(retrieved_sources))
    }