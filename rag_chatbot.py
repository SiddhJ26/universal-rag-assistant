import json
import faiss
import numpy as np
import torch
from google import genai
from dotenv import load_dotenv
from threading import Thread
import time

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
import re
from rapidfuzz import process
# -----------------------------------
# GLOBAL INDEXES
# -----------------------------------
load_dotenv()
website_vocab = set()
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
LLM_PROVIDER = "gemini"

def generate_with_local_model(prompt):
    messages= [
        {
            "role": "user",
            "content": prompt
        }
    ]

    text =tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=False,
        repetition_penalty=1.2,
        eos_token_id=tokenizer.eos_token_id
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    answer = response.split(
        "assistant"
    )[-1].strip()

    return answer
def generate_with_gemini(prompt):
    gemini_start= time.time()
    retry_delays = [5, 10]

    for attempt in range(len(retry_delays) + 1):

        try:

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            gemini_time = time.time() - gemini_start
            print(
                f"Gemini Generation: "
                f"{gemini_time:.3f}s"
            )
            return response.text.strip()

        except Exception as e:

            error_msg = str(e)

            print(f"\nGemini Error: {error_msg}")

            # QUOTA EXCEEDED
            if (
                "429" in error_msg
                or "RESOURCE_EXHAUSTED" in error_msg
            ):

                print(
                    "\nGemini quota exceeded. "
                    "Falling back to local model..."
                )

                return generate_with_local_model(
                    prompt
                )

            # TEMPORARY SERVER ISSUE
            if (
                "503" in error_msg
                or "UNAVAILABLE" in error_msg
            ):

                if attempt < len(retry_delays):

                    wait_time = retry_delays[attempt]

                    print(
                        f"Retrying Gemini in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                    continue

                print(
                    "\nGemini unavailable. "
                    "Falling back to local model..."
                )

                return generate_with_local_model(
                    prompt
                )

            print(
                "\nUnknown Gemini error. "
                "Falling back to local model..."
            )

            return generate_with_local_model(
                prompt
            )

    return generate_with_local_model(prompt)


def build_vocabulary(chunks):

    vocab = set()

    QUESTION_WORDS = {
        "what",
        "why",
        "how",
        "when",
        "where",
        "who",
        "which",
        "is",
        "are",
        "can",
        "does",
        "do"
    }

    vocab.update(QUESTION_WORDS)

    for chunk in chunks:

        text = chunk["chunk"]

        words = re.findall(
            r"\b[a-zA-Z][a-zA-Z0-9\-]+\b",
            text
        )

        for word in words:

            word = word.lower()

            if len(word) >= 3:

                vocab.add(word)

    return vocab

def correct_query_from_vocab(
    query,
    threshold=75
):

    corrected_words = []
    COMMON_FIXES = {
    "wat": "what",
    "waht": "what",
    "hwo": "how",
    "membrship": "membership",
    "memebr": "member",
    "presdent": "president",
    "ceoo": "ceo",
    "benfits": "benefits",
    "cst": "cost"
    }
    for word in query.split():
        if word.lower() in COMMON_FIXES:

            corrected_words.append(
                COMMON_FIXES[word.lower()]
            )

            continue
        # Ignore tiny words
        if len(word) <= 2:

            corrected_words.append(word)

            continue
        if word.lower() in website_vocab:
            corrected_words.append(word)
            continue
        match = process.extractOne(
            word.lower(),
            website_vocab
        )
        if (
            match
            and match[1] >= threshold
        ):

            corrected_words.append(
                match[0]
            )

        else:

            corrected_words.append(
                word
            )

    return " ".join(
        corrected_words
    )
# -----------------------------------
# INITIAL LOAD
# -----------------------------------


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
LOAD_LOCAL_FALLBACK = True

if LOAD_LOCAL_FALLBACK:

    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

    print("Loading tokenizer...")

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

    if len(chunks) == 0:
        return [], []

    index_path = (
        f"indexes/{website_id}.faiss"
    )

    if not os.path.exists(index_path):
        return [], []

    index = faiss.read_index(index_path)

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
    embedding_start = time.time()
    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )
    embedding_time = time.time() - embedding_start
    print(f"Embedding time: {embedding_time:.3f}s")
    query_lower = query.lower()

    # ------------------------------
    # FAISS SEARCH
    # ------------------------------

    faiss_k = 50
    faiss_start = time.time()
    distances, indices = index.search(
        query_embedding,
        faiss_k
    )
    faiss_time = time.time() - faiss_start

    faiss_rank = {}

    for rank, idx in enumerate(
        indices[0]
    ):
        faiss_rank[idx] = rank + 1

    # ------------------------------
    # BM25 SEARCH
    # ------------------------------

    query_tokens = query_lower.split()
    bm25_start = time.time()
    bm25_scores = bm25.get_scores(
        query_tokens
    )
    bm25_time = time.time() - bm25_start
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
    rerank_start = time.time()
    rerank_scores = reranker.predict(
        rerank_pairs
    )
    rerank_time = time.time() - rerank_start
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
    print("\n===== RETRIEVAL LATENCY =====")

    print(
        f"Embedding : "
        f"{embedding_time:.3f}s"
    )

    print(
        f"FAISS     : "
        f"{faiss_time:.3f}s"
    )

    print(
        f"BM25      : "
        f"{bm25_time:.3f}s"
    )

    print(
        f"Reranker  : "
        f"{rerank_time:.3f}s"
    )

    print("============================")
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

4. If the answer is explicitly present anywhere in the retrieved context:
- Answer it directly.

5. Only output:

This information is not available in the provided context.

if the answer cannot be found anywhere in the retrieved context.

6. For questions about current, latest, recent, next, upcoming, or other time-sensitive topics:
- Answer only if the retrieved context explicitly contains the information.
- Do not guess or assume.

7. Do not:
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
    global website_vocab
    total_start = time.time()
    all_chunks = get_chunks_by_website(
        website_id
    )

    website_vocab = build_vocabulary(
        all_chunks
    )
    
    print(
        f"Vocabulary size: {len(website_vocab)}"
    )    
    correction_start = time.time()
    corrected_query = correct_query_from_vocab(query)
    correction_time = time.time() - correction_start

    if corrected_query != query:
        print(f"Original : {query}")
        print(f"Corrected: {corrected_query}")

    query = corrected_query
    print(
        f"Query Correction: " 
        f"Correction time: {correction_time:.3f}s"
    )
    print(
        "FINAL QUERY:",
        query
    )
    retrieval_start = time.time()
    retrieved_chunks, sources = retrieve(
    website_id, 
    query                   
    )
    retrieval_time = time.time() - retrieval_start
    print(
        f"Retrieval: "
        f"Retrieval time: {retrieval_time:.3f}s"
    )
    # -----------------------------------
    # EMPTY RETRIEVAL
    # -----------------------------------

    if len(retrieved_chunks) == 0:

        total_time = (
            time.time() - total_start
        )

        print(
            f"TOTAL LATENCY: "
            f"{total_time:.3f}s"
        )

        return (
            "I could not find relevant information.",
            []
        )

    context = ""

    for i, chunk in enumerate(retrieved_chunks):
        context += f"\n[CHUNK {i+1}]\n"
        context += chunk
        context += "\n"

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
    if LLM_PROVIDER == "gemini":

        text = messages[0]["content"] + "\n\n"

        for msg in messages[1:]:
            text += msg["content"] + "\n\n"

    else:

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    # -----------------------------------
    # TOKENIZE
    # -----------------------------------
    if LLM_PROVIDER == "local":

        inputs = tokenizer(
            text,
            return_tensors="pt"
        ).to(model.device)

    # -----------------------------------
    # GENERATE
    # -----------------------------------

    if LLM_PROVIDER == "gemini":
        generation_start = time.time()
        answer = generate_with_gemini(text)
        generation_time = time.time() - generation_start
        print(
            f"LLM Generation: "
            f"{generation_time:.3f}s"
        )

    else:

        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id
        )

        response = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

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
    total_time = time.time() - total_start

    print("\n========== LATENCY ==========")

    print(
        f"Correction : "
        f"{correction_time:.3f}s"
    )

    print(
        f"Retrieval  : "
        f"{retrieval_time:.3f}s"
    )

    print(
        f"Generation : "
        f"{generation_time:.3f}s"
    )

    print(
        f"Total      : "
        f"{total_time:.3f}s"
    )

    print("=============================")


# -----------------------------------
# STREAMING GENERATION
# -----------------------------------

def stream_answer(
    website_id,
    query,
    chat_history
):
    total_start = time.time()
    global website_vocab

    all_chunks = get_chunks_by_website(
        website_id
    )

    website_vocab = build_vocabulary(
        all_chunks
    )
    print(
        f"Vocabulary size: {len(website_vocab)}"
    )
    corrected_query = correct_query_from_vocab(query)

    if corrected_query != query:
        print(f"Original : {query}")
        print(f"Corrected: {corrected_query}")

    query = corrected_query

    retrieved_chunks, sources = retrieve(
        website_id,
        query
    )

    if len(retrieved_chunks) == 0:

        yield "I could not find relevant information."

        return

    context = "\n\n".join(
        retrieved_chunks
    )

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

    if LLM_PROVIDER == "gemini":

        text = messages[0]["content"] + "\n\n"

        for msg in messages[1:]:
            text += msg["content"] + "\n\n"

    else:

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    # -----------------------------------
    # TOKENIZE
    # -----------------------------------

    if LLM_PROVIDER == "local":

        inputs = tokenizer(
            text,
            return_tensors="pt"
        ).to(model.device)

    # -----------------------------------
    # STREAMER
    # -----------------------------------
    if LLM_PROVIDER == "gemini":

        full_response = generate_with_gemini(text)

        yield full_response
    else:

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=60,
            do_sample=False,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id
        )

        thread = Thread(
            target=model.generate,
            kwargs=generation_kwargs
        )

        thread.start()

        full_response = ""
        for token in streamer:

            token = token.replace("</s>", "")

            full_response += token

            yield token
    # -----------------------------------
    # STREAM TOKENS
    # -----------------------------------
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
    total_latency = time.time() - total_start

    print("\n===== TOTAL LATENCY =====")
    print(f"Total Time : {total_latency:.3f}s")
    print("=========================\n")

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
