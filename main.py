from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database_helper import create_website
from pydantic import BaseModel

import subprocess
import sys

from fastapi.responses import StreamingResponse
from rag_chatbot import (generate_answer,stream_answer,chat_history,load_indexes)


# -----------------------------------
# FASTAPI APP
# -----------------------------------

app = FastAPI()


# -----------------------------------
# ENABLE CORS
# -----------------------------------

app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)


# -----------------------------------
# REQUEST MODELS
# -----------------------------------

class WebsiteRequest(BaseModel):

    url: str


class ChatRequest(BaseModel):

    question: str


# -----------------------------------
# HOME ROUTE
# -----------------------------------

@app.get("/")

def home():

    return {

        "message":
        "RAG Website QA Assistant API Running"
    }

# -----------------------------------
# INGEST WEBSITE
# -----------------------------------

@app.post("/ingest")

def ingest_website(
    request: WebsiteRequest
):

    try:
        website_name=(
            request.url
            .replace("https://", "")
            .replace("http://", "")
            .split("/")[0]
        )

        website_id=create_website(
            website_name,
            request.url
        )
        print(
            f"Createed website with ID: {website_id}"
        )
        with open("temp_url.txt", "w", encoding="utf-8") as f:
            f.write(request.url)

        subprocess.run(
            [sys.executable, "crawler.py"],
            check=True
        )
        subprocess.run(
            [sys.executable, "chunking.py"],
            check=True
        )
        subprocess.run(
            [sys.executable, "embedding_index.py"],
            check=True
        )
        load_indexes()
        return {"message": "Website ingested successfully!"}

    except Exception as e:

        return {"message": f"Error: {str(e)}"}


# -----------------------------------
# CHAT ENDPOINT
# -----------------------------------

@app.post("/chat")

def chat(
    request: ChatRequest
):

    try:

        answer, sources = generate_answer(
            request.question,chat_history
        )

        return {

            "answer": answer,

            "sources": list(set(sources))
        }

    except Exception as e:

        import traceback

        traceback.print_exc()

        return {

            "answer":
            f"Error: {type(e).__name__}: {str(e)}",

            "sources": []
        }
    
@app.post("/stream")
def stream_chat(
        request:ChatRequest
):
    return StreamingResponse(
        stream_answer(request.question,chat_history),
        media_type="text/plain"
    )