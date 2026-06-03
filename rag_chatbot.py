import json
import faiss
import numpy as np
import torch

from threading import Thread


from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer
)

from rank_bm25 import BM25Okapi
import os

# -----------------------------------
# GLOBAL INDEXES
# -----------------------------------

chunks = []
index = None
bm25 = None


# -----------------------------------
# LOAD / RELOAD INDEXES
# -----------------------------------

def load_indexes():

    global chunks
    global index
    global bm25

    if (
        not os.path.exists("chunks.json")
        or
        not os.path.exists("faiss.index")
    ):

        print(
            "\nNo index files found."
        )

        chunks = []
        index = None
        bm25 = None

        return

    print("\nLoading chunks...")

    with open(
        "chunks.json",
        "r",
        encoding="utf-8"
    ) as f:

        chunks = json.load(f)

    print("Loading FAISS index...")

    index = faiss.read_index(
        "faiss.index"
    )

    tokenized_chunks = [

        chunk["chunk"].lower().split()

        for chunk in chunks
    ]

    bm25 = BM25Okapi(
        tokenized_chunks
    )

    print(
        f"Loaded {len(chunks)} chunks"
    )

    print(
        f"FAISS vectors: {index.ntotal}"
    )

    print("BM25 loaded!")


# -----------------------------------
# INITIAL LOAD
# -----------------------------------

load_indexes()


print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5",
    device="cuda"
)


# -----------------------------------
# CHAT MEMORY
# -----------------------------------

chat_history = []


# -----------------------------------
# LOAD RERANKER
# -----------------------------------

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cuda"
)

print("Reranker loaded!")


# -----------------------------------
# LOAD LLM
# -----------------------------------

MODEL_NAME = (
    "Qwen/Qwen2.5-3B-Instruct"
)

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Loading model...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quant_config,
    device_map="auto"
)

print("LLM loaded successfully!")


# -----------------------------------
# RETRIEVAL FUNCTION
# -----------------------------------

def retrieve(
    query,
    top_k=2
):
    if index is None or bm25 is None:

        return [], []
    # ------------------------------
    # QUERY EMBEDDING
    # ------------------------------

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    query_lower = query.lower()

    # ------------------------------
    # FAISS SEARCH
    # ------------------------------

    faiss_k = 50

    distances, indices = index.search(
        query_embedding,
        faiss_k
    )

    faiss_rank = {}

    for rank, idx in enumerate(
        indices[0]
    ):
        faiss_rank[idx] = rank + 1

    # ------------------------------
    # BM25 SEARCH
    # ------------------------------

    query_tokens = query_lower.split()

    bm25_scores = bm25.get_scores(
        query_tokens
    )

    bm25_ranked = np.argsort(
        bm25_scores
    )[::-1][:50]

    bm25_rank = {}

    for rank, idx in enumerate(
        bm25_ranked
    ):
        bm25_rank[idx] = rank + 1

    # ------------------------------
    # RRF FUSION
    # ------------------------------

    hybrid_results = []

    all_candidates = set(
        faiss_rank.keys()
    ).union(
        bm25_rank.keys()
    )

    k = 60

    for idx in all_candidates:

        rrf_score = 0

        if idx in faiss_rank:
            rrf_score += (
                1 /
                (k + faiss_rank[idx])
            )

        if idx in bm25_rank:
            rrf_score += (
                1 /
                (k + bm25_rank[idx])
            )

        hybrid_results.append(
            (
                rrf_score,
                chunks[idx]
            )
        )

    hybrid_results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # ------------------------------
    # TOP CANDIDATES
    # ------------------------------

    candidate_chunks = []

    for score, chunk_data in hybrid_results[:20]:

        candidate_chunks.append(
            chunk_data
        )

    # ------------------------------
    # RERANKER
    # ------------------------------

    rerank_pairs = []

    for chunk_data in candidate_chunks:

        rerank_pairs.append([
            query,
            chunk_data["chunk"]
        ])

    rerank_scores = reranker.predict(
        rerank_pairs
    )

    reranked_results = list(
        zip(
            rerank_scores,
            candidate_chunks
        )
    )

    reranked_results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # ------------------------------
    # FINAL RESULTS
    # ------------------------------

    retrieved_chunks = []

    retrieved_sources = []

    seen_chunks = set()

    for score, chunk_data in reranked_results:

        chunk_text = chunk_data["chunk"]

        if chunk_text in seen_chunks:
            continue

        seen_chunks.add(chunk_text)

        retrieved_chunks.append(
            chunk_text
        )

        retrieved_sources.append(
            chunk_data["url"]
        )

        if len(retrieved_chunks) >= top_k:
            break

    return retrieved_chunks, retrieved_sources
# -----------------------------------
# BUILD CHAT MESSAGES
# -----------------------------------

def build_messages(
    query,
    context,
    chat_history
):

    recent_history = []

    messages = [

        {
            "role": "system",
            "content":
            """
You are a strict retrieval-based AI assistant.

Rules:
- Use ONLY the retrieved context.
- If the answer appears in the context, answer directly.
- Do NOT say "could be", "might be", "appears to be".
- Do NOT hedge when the answer is explicitly present.
- If the context contains names, titles, dates or facts,
  use them directly.
- Only say
  "I could not find that information in the retrieved context."
  when the answer truly does not appear.

Answer in 2-4 sentences maximum."""
        }
    ]

    # -----------------------------------
    # ADD MEMORY
    # -----------------------------------

    messages.extend(
        recent_history
    )

    # -----------------------------------
    # CURRENT QUESTION
    # -----------------------------------

    messages.append(

        {
            "role": "user",
            "content":
            f"""
Retrieved Context:
{context}

Question:
{query}
"""
        }
    )

    return messages


# -----------------------------------
# NORMAL GENERATION
# -----------------------------------

def generate_answer(
    query,
    chat_history
):

    retrieved_chunks, sources = retrieve(
        query
    )

    # -----------------------------------
    # EMPTY RETRIEVAL
    # -----------------------------------

    if len(retrieved_chunks) == 0:

        return (
            "I could not find relevant information.",
            []
        )

    context = "\n\n".join(
        retrieved_chunks
    )

    print("\nRETRIEVED CONTEXT:\n")

    print(context)

    print("\n" + "=" * 80)

    # -----------------------------------
    # BUILD PROMPT
    # -----------------------------------

    messages = build_messages(

        query,
        context,
        chat_history
    )

    # -----------------------------------
    # APPLY CHAT TEMPLATE
    # -----------------------------------

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # -----------------------------------
    # TOKENIZE
    # -----------------------------------
    print("\nFINAL PROMPT:\n")
    print(text[:5000])
    print("\n" + "="*100)
    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    # -----------------------------------
    # GENERATE
    # -----------------------------------

    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.0,
        do_sample=False,
        repetition_penalty=1.2
    )

    # -----------------------------------
    # DECODE
    # -----------------------------------

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # -----------------------------------
    # EXTRACT ANSWER
    # -----------------------------------

    answer = response.split(
        "assistant"
    )[-1].strip()

    # -----------------------------------
    # SAVE MEMORY
    # -----------------------------------

    chat_history.append({

        "role": "user",

        "content": query
    })

    chat_history.append({

        "role": "assistant",

        "content": answer
    })

    unique_sources = list(
    dict.fromkeys(sources)
    )

    return answer, unique_sources


# -----------------------------------
# STREAMING GENERATION
# -----------------------------------

def stream_answer(
    query,
    chat_history
):

    retrieved_chunks, sources = retrieve(
        query
    )

    if len(retrieved_chunks) == 0:

        yield "I could not find relevant information."

        return

    context = "\n\n".join(
        retrieved_chunks
    )

    print("\nRETRIEVED CONTEXT:\n")

    print(context)

    print("\n" + "=" * 80)

    # -----------------------------------
    # BUILD PROMPT
    # -----------------------------------

    messages = build_messages(

        query,
        context,
        chat_history
    )

    # -----------------------------------
    # APPLY CHAT TEMPLATE
    # -----------------------------------

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # -----------------------------------
    # TOKENIZE
    # -----------------------------------

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    # -----------------------------------
    # STREAMER
    # -----------------------------------

    streamer = TextIteratorStreamer(

        tokenizer,

        skip_prompt=True,

        skip_special_tokens=True
    )

    generation_kwargs = dict(

        **inputs,

        streamer=streamer,

        max_new_tokens=250,

        temperature=0.0,

        do_sample=False,

        repetition_penalty=1.2
    )

    # -----------------------------------
    # BACKGROUND THREAD
    # -----------------------------------

    thread = Thread(

        target=model.generate,

        kwargs=generation_kwargs
    )

    thread.start()

    full_response = ""

    # -----------------------------------
    # STREAM TOKENS
    # -----------------------------------

    for token in streamer:

        token = token.replace(
            "</s>",
            ""
        )

        full_response += token

        yield token

# ------------------------
# SEND SOURCES
# ------------------------

    unique_sources = list(
        dict.fromkeys(sources)
    )

    if unique_sources:

        yield "\n\nSources:\n"

        for source in unique_sources:

            yield f"- {source}\n"

    # -----------------------------------
    # SAVE MEMORY
    # -----------------------------------

    chat_history.append({

        "role": "user",

        "content": query
    })

    chat_history.append({

        "role": "assistant",

        "content": full_response
    })


# -----------------------------------
# TERMINAL CHAT LOOP
# -----------------------------------

if __name__ == "__main__":

    print("\nRAG Chatbot Started!")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("You: ")

        if query.lower() == "exit":

            break

        answer, sources = generate_answer(
            query,
            chat_history
        )

        print("\nAI Answer:\n")

        print(answer)

        print("\nSources:\n")

        for source in set(sources):

            print(source)

        print("\n" + "=" * 80)
