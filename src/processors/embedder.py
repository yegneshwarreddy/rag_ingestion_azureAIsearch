from sentence_transformers import SentenceTransformer

# Load once globally
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks):
    texts = [c["content"] for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings


# 🔥 NEW FUNCTION (for fast query embedding)
def embed_query(text):
    return model.encode([text])[0]