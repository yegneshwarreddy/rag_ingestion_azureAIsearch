import pickle
import os
import sys
import ollama

from ...processors.embedder import embed_query
from ...processors.azure_vector_store import AzureVectorStore

# Load cache ONCE at startup
try:
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
except FileNotFoundError:
    chunks = None

try:
    with open("embeddings.pkl", "rb") as f:
        embeddings = pickle.load(f)
except FileNotFoundError:
    embeddings = None

# Lazy load store to avoid errors if env vars aren't set
store = None
store_error = None

def get_store():
    global store, store_error
    if store is not None:
        return store
    if store_error:
        raise RuntimeError(f"Azure Vector Store not available: {store_error}")
    
    try:
        store = AzureVectorStore()
        return store
    except Exception as e:
        store_error = str(e)
        raise RuntimeError(f"Failed to initialize Azure Vector Store: {e}\nMake sure AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_KEY environment variables are set.")

def ask_question(user_query: str):

    queries = [q.strip() for q in user_query.split("and")]

    all_results = []

    for q in queries:

        q_embedding = embed_query(q)

        results = get_store().search(q, q_embedding, top_k=5)

        for r in results:
            all_results.append({"content": r})

    unique_results = {
        r["content"]: r for r in all_results
    }.values()

    context = "\n\n".join(
        [r["content"] for r in unique_results]
    )

    prompt = f"""
You are a strict assistant.

Use ONLY the provided context.

Context:
{context}

Question:
{user_query}

Answer:
"""

    response = ollama.chat(
        model="mistral",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "answer": response["message"]["content"],
        "chunks_used": list(unique_results)
    }