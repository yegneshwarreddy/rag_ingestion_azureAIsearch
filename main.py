from src.loaders.pdf_loader import load_pdf
from config import INPUT_FILE
from src.processors.classifier import classify_elements
from src.processors.normalizer import normalize_elements
from src.processors.table_processor import process_tables
from src.loaders.table_loader import extract_tables
from src.processors.chunker import merge_elements, chunk_elements
from src.processors.embedder import embed_chunks
from src.processors.vector_store import FAISSStore
import ollama

# =========================
# 1. LOAD + PROCESS ONCE
# =========================
print("🚀 Building RAG pipeline...")

elements = load_pdf(INPUT_FILE)
camelot_tables = extract_tables(INPUT_FILE)

normalized = normalize_elements(elements)
structured = classify_elements(normalized)

text_elements = structured["text"]

# Process tables
tables = process_tables(camelot_tables)

# Merge + chunk
merged = merge_elements(text_elements, tables)
chunks = chunk_elements(merged)

print(f"✅ Chunks ready: {len(chunks)}")

# =========================
# 2. EMBEDDINGS + FAISS
# =========================
embeddings = embed_chunks(chunks)

dim = len(embeddings[0])
store = FAISSStore(dim)
store.add(embeddings, chunks)

print("✅ FAISS index ready")

# =========================
# 3. INTERACTIVE LOOP
# =========================
print("\n💬 Ask your questions (type 'exit' to quit)\n")

while True:
    user_query = input("👉 You: ")

    if user_query.lower() == "exit":
        print("👋 Exiting RAG system...")
        break

    # 🔥 Multi-query (simple split)
    queries = [q.strip() for q in user_query.split("and")]

    all_results = []

    for q in queries:
        if not q:
            continue

        q_embedding = embed_chunks([{"content": q}])[0]
        results = store.search(q_embedding, top_k=5)
        all_results.extend(results)

    # Remove duplicates
    unique_results = {r["content"]: r for r in all_results}.values()

    # Debug (optional)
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