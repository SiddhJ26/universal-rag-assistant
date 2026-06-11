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
from database_helper import (get_chunks_by_website)

from rank_bm25 import BM25Okapi
import os

# -----------------------------------
# GLOBAL INDEXES
# -----------------------------------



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
    print(f"\nLoaded index for website {website_id}")
    print("Vectors:", index.ntotal)
    print("DB chunks:", len(chunks))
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
    website_id,
    query,
    top_k=3
):

    chunks = get_chunks_by_website(
        website_id
    )

    print("\nDEBUG")
    print("Website:", website_id)
    print("DB chunks:", len(chunks))

    if len(chunks) == 0:
        return [], []

    index = faiss.read_index(
        f"indexes/{website_id}.faiss"
    )

    print("FAISS vectors:", index.ntotal)
    if len(chunks) == 0:

        return [], []

    tokenized_chunks = [

        chunk["chunk"].lower().split()

        for chunk in chunks
    ]

    bm25 = BM25Okapi(
        tokenized_chunks
    )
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
    print("\nTOP HYBRID RESULTS:\n")

    for score, chunk_data in hybrid_results[:20]:

        print(
            f"\nRRF Score: {score}"
        )

        print(
            chunk_data["url"]
        )

        print(
            chunk_data["chunk"][:200]
        )

        print("-" * 80)
    # ------------------------------
    # TOP CANDIDATES
    # ------------------------------

    candidate_chunks = []

    for score, chunk_data in hybrid_results[:50]:

        candidate_chunks.append(
            chunk_data
        )
    print("\nTOP HYBRID CANDIDATES")

    for i, (_, chunk) in enumerate(hybrid_results[:10]):
        print(f"\nCandidate {i+1}")
        print(chunk["url"])
        print(chunk["chunk"][:300])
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
    print("\nRERANKED RESULTS\n")

    for score, chunk_data in reranked_results[:20]:

        print(f"Score: {score}")

        print(chunk_data["url"])

        print(chunk_data["chunk"][:300])

        print("-" * 80)
    # ------------------------------
    # FINAL RESULTS
    # ------------------------------

    retrieved_chunks = []

    retrieved_sources = []

    seen_chunks = set()
    seen_urls=set()
    for score, chunk_data in reranked_results:
        if score < 0:
            continue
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
    print("Retrieved sources:", retrieved_sources)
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
You are a retrieval-based question answering system.

Use ONLY the retrieved context.

Rules:

1. If the answer is explicitly present in the context:
- Answer directly.
- Prefer extraction over summarization.
- Return names, dates, titles, and numbers exactly as written.

2. If the question requires combining information:
- Combine information from multiple retrieved passages.
- Use only information present in the context.

3. If the question contains an assumption that is contradicted by the context:
- Correct the assumption using the context.
- Do not continue with the incorrect premise.

4. If the context does not contain enough information:
Output exactly:

This information is not available in the provided context.

5. For questions about current, latest, recent, next, upcoming, or other time-sensitive topics:
- Answer only if the retrieved context explicitly contains the information.
- Do not guess or assume.

6. Do not:
- Use outside knowledge.
- Speculate.
- Infer unstated facts.
- Explain your reasoning.
- Mention the retrieval process.

Answer as briefly as possible."""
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
    website_id,
    query,
    chat_history
):

    retrieved_chunks, sources = retrieve(
        website_id,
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

    context = ""

    for i, chunk in enumerate(retrieved_chunks):
        context += f"\n[CHUNK {i+1}]\n"
        context += chunk
        context += "\n"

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
        max_new_tokens=60,
        temperature=0.0,
        do_sample=False,
        repetition_penalty=1.2,
        eos_token_id=tokenizer.eos_token_id
    )

    # -----------------------------------
    # DECODE
    # -----------------------------------

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    print("\nRAW MODEL OUTPUT:\n")
    print(response)
    print("\n" + "="*100)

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
    website_id,
    query,
    chat_history
):

    retrieved_chunks, sources = retrieve(
        website_id,
        query
    )
    for i, chunk in enumerate(retrieved_chunks):
        print("\nCHUNK", i)
        print(chunk[:300])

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
    print("\nFINAL PROMPT:\n")
    print(text[:5000])
    print("\n" + "="*100)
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

        max_new_tokens=60,

        temperature=0.0,

        do_sample=False,

        repetition_penalty=1.2,

        eos_token_id=tokenizer.eos_token_id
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
    print("\nMODEL RESPONSE:\n")
    print(full_response)
    print("\n" + "="*100)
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
