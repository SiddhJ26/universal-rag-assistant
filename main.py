from services.crawler_service import (
    crawl_website
)

from services.chunking_service import (
    create_chunks
)

from services.embedding_service import (
    build_faiss_index
)
from database_helper import(
    create_website,
    save_document,
    save_chunk,
    get_all_websites
)
import json
import faiss
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
    website_id: int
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
            f"Created website with ID: {website_id}"
        )
        documents = crawl_website(
            request.url
        )
        for doc in documents:

            save_document(
                website_id,
                doc["url"],
                doc["content"]
            )
        with open(
            "documents.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                documents,
                f,
                indent=2,
                ensure_ascii=False
            )
        chunks = create_chunks(
            documents
        )
        for chunk in chunks:

            save_chunk(
                website_id,
                chunk["url"],
                chunk["chunk"]
            )
        with open(
            "chunks.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                chunks,
                f,
                indent=2,
                ensure_ascii=False
            )
        index = build_faiss_index(
            chunks
        )
        faiss.write_index(
            index,
            f"indexes/{website_id}.faiss"
        )
        return {
            "website_id": website_id,
            "website_name": website_name,
            "message": "Website ingested successfully!"}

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
            request.website_id,request.question,chat_history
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
        stream_answer(request.website_id, request.question, chat_history),
        media_type="text/plain"
    )

@app.get("/websites")
def get_websites():

    return get_all_websites()