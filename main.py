from src.loaders.pdf_loader import load_pdf
from config import INPUT_FILE
from src.processors.classifier import classify_elements
from src.processors.normalizer import normalize_elements
from src.processors.table_processor import process_tables
from src.loaders.table_loader import extract_tables
from src.processors.chunker import merge_elements, chunk_elements
from src.processors.embedder import embed_chunks
from src.processors.vector_store import FAISSStore

elements = load_pdf(INPUT_FILE)
camelot_tables = extract_tables(INPUT_FILE)

# DEBUG SAMPLE
for i, el in enumerate(elements[:10]):
    print(f"\n--- Element {i} ---")
    print("Type:", el.category)
    print("Text Preview:", el.text[:200])

normalized = normalize_elements(elements)

print(f"[NORMALIZER] Elements: {len(normalized)}")

for i in range(5):
    print(normalized[i])


structured = classify_elements(normalized)


tables = process_tables(camelot_tables)

print("\n[TABLE SAMPLE]")
print(tables[0])

structured = classify_elements(normalized)

text_elements = structured["text"]
table_elements = structured["tables"]

# ✅ Process tables
tables = process_tables(table_elements)

# ✅ Merge text + tables
merged = merge_elements(text_elements, tables)

# ✅ Chunk
chunks = chunk_elements(merged)

print(f"\n[CHUNKING] Total chunks: {len(chunks)}")

# Debug sample
for i, c in enumerate(chunks[:5]):
    print(f"\n--- CHUNK {i} ---")
    print(c["content"][:300])

# ✅ Embed
# ✅ Generate embeddings
embeddings = embed_chunks(chunks)

print(f"\n[EMBEDDINGS] Generated {len(embeddings)} vectors")

# ✅ Create FAISS index
dim = len(embeddings[0])
store = FAISSStore(dim)

store.add(embeddings, chunks)

print("[FAISS] Index built")


query = "What is stock market?"

query_embedding = embed_chunks([{"content": query}])[0]

results = store.search(query_embedding, top_k=5)

print("\n🔍 QUERY RESULTS:\n")

for i, r in enumerate(results):
    print(f"\n--- RESULT {i} ---")
    print(r["content"][:300])