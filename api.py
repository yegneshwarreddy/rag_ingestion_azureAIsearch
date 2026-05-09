from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from src.loaders.pdf_loader import load_pdf
from config import INPUT_FILE
from src.processors.classifier import classify_elements
from src.processors.normalizer import normalize_elements
from src.processors.table_processor import process_tables
from src.loaders.table_loader import extract_tables
from src.processors.chunker import merge_elements, chunk_elements
from src.processors.embedder import embed_chunks, embed_query
from src.processors.azure_vector_store import AzureVectorStore

import ollama
from dotenv import load_dotenv
import os
import pickle

load_dotenv()

app = FastAPI()

# 🔥 CORS (IMPORTANT for React)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict later in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("🚀 Starting RAG API...")

# =========================
# GLOBAL STATE (LOAD ONCE)
# =========================

USE_AZURE = True

chunks = None
embeddings = None
store = None


def initialize_system():
    global chunks, embeddings, store

    print("⚡ Initializing RAG system...")

    # =========================
    # LOAD CACHE OR INGEST
    # =========================

    if os.path.exists("chunks.pkl") and os.path.exists("embeddings.pkl"):
        print("⚡ Loading cached chunks + embeddings...")

        with open("chunks.pkl", "rb") as f:
            chunks = pickle.load(f)

        with open("embeddings.pkl", "rb") as f:
            embeddings = pickle.load(f)

    else:
        print("🚀 Running ingestion...")

        elements = load_pdf(INPUT_FILE)

        USE_TABLES = False

        if USE_TABLES:
            camelot_tables = extract_tables(INPUT_FILE)
            tables = process_tables(camelot_tables)
        else:
            tables = []

        normalized = normalize_elements(elements)
        structured = classify_elements(normalized)

        text_elements = structured["text"]

        merged = merge_elements(text_elements, tables)
        chunks = chunk_elements(merged)

        print(f"✅ Chunks ready: {len(chunks)}")

        embeddings = embed_chunks(chunks)

        with open("chunks.pkl", "wb") as f:
            pickle.dump(chunks, f)

        with open("embeddings.pkl", "wb") as f:
            pickle.dump(embeddings, f)

    # =========================
    # VECTOR STORE
    # =========================

    if USE_AZURE:
        store = AzureVectorStore()
        print("✅ Using Azure Vector Search")

    else:
        from src.processors.vector_store import FAISSStore

        dim = len(embeddings[0])
        store = FAISSStore(dim)
        store.add(embeddings, chunks)

        print("✅ Using FAISS")


# Run once on startup
initialize_system()


# =========================
# REQUEST MODEL
# =========================

class QueryRequest(BaseModel):
    query: str


# =========================
# API ENDPOINT
# =========================

@app.post("/ask")
def ask(req: QueryRequest):
    user_query = req.query

    queries = [q.strip() for q in user_query.split("and")]

    all_results = []

    for q in queries:
        if not q:
            continue

        q_embedding = embed_query(q)

        results = store.search(q, q_embedding, top_k=10)

        if USE_AZURE:
            for r in results:
                all_results.append({"content": r})
        else:
            all_results.extend(results)

    # Remove duplicates
    unique_results = {r["content"]: r for r in all_results}.values()

    # Build context
    context = "\n\n".join([r["content"] for r in unique_results])

    # Prompt
    prompt = f"""
You are a strict assistant.

Use ONLY the provided context to answer the question.

Rules:
1. If answer is NOT present in the context → say "I don't know"
2. Do NOT use your own knowledge
3. Do NOT guess

Context:
{context}

Question:
{user_query}

Answer:
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "answer": response["message"]["content"],
        "chunks": [r["content"][:200] for r in unique_results][:3]
    }