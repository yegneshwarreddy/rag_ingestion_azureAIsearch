from src.loaders.pdf_loader import load_pdf
from config import INPUT_FILE
from src.processors.classifier import classify_elements
from src.processors.normalizer import normalize_elements
from src.processors.table_processor import process_tables
from src.loaders.table_loader import extract_tables
from src.processors.chunker import merge_elements, chunk_elements
from src.processors.embedder import embed_chunks, embed_query
# from src.processors.vector_store import FAISSStore   ###only when using local vector db
from src.processors.azure_vector_store import AzureVectorStore

import ollama
from dotenv import load_dotenv
import os
import pickle

load_dotenv()

print("🚀 Starting RAG system...")

# =========================
# 1 + 2. INGESTION + CACHE
# =========================

if os.path.exists("chunks.pkl") and os.path.exists("embeddings.pkl"):
    print("⚡ Loading cached chunks + embeddings...")

    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    with open("embeddings.pkl", "rb") as f:
        embeddings = pickle.load(f)

else:
    print("🚀 Running full ingestion (first time)...")

    elements = load_pdf(INPUT_FILE)

    USE_TABLES = False   # 🔥 turn ON only if needed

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

    # 🔥 SAVE CACHE
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    with open("embeddings.pkl", "wb") as f:
        pickle.dump(embeddings, f)

# =========================
# 3. VECTOR STORE SWITCH
# =========================

USE_AZURE = True   # 🔥 toggle

if USE_AZURE:
    store = AzureVectorStore()

    upload_choice = input("Upload to Azure? (yes/no): ").strip().lower()
    if upload_choice == "yes":
        store.upload(chunks, embeddings)

else:
    from src.processors.vector_store import FAISSStore

    dim = len(embeddings[0])
    store = FAISSStore(dim)
    store.add(embeddings, chunks)

    print("✅ FAISS index ready")

# =========================
# 4. INTERACTIVE LOOP
# =========================

print("\n💬 Ask your questions (type 'exit' to quit)\n")

while True:
    user_query = input("👉 You: ")

    if user_query.lower() == "exit":
        print("👋 Exiting RAG system...")
        break

    queries = [q.strip() for q in user_query.split("and")]

    all_results = []

    for q in queries:
        if not q:
            continue

        # 🔥 Fast query embedding
        q_embedding = embed_query(q)

        # 🔥 Hybrid search (Azure)
        results = store.search(q, q_embedding, top_k=5)

        # Normalize format
        if USE_AZURE:
            for r in results:
                all_results.append({"content": r})
        else:
            all_results.extend(results)

    # Remove duplicates
    unique_results = {r["content"]: r for r in all_results}.values()

    # Debug
    print("\n🔍 Retrieved Chunks:")
    for i, r in enumerate(list(unique_results)[:3]):
        print(f"\n--- {i} ---")
        print(r["content"][:200])

    # Build context
    context = "\n\n".join([r["content"] for r in unique_results])

    # Strict prompt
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

    print("\n🤖 Answer:\n")
    print(response["message"]["content"])
    print("\n" + "="*50 + "\n")