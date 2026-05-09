from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
import os, uuid

class AzureVectorStore:
    def __init__(self):
        self.client = SearchClient(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            index_name="rag-index",
            credential=AzureKeyCredential(os.getenv("AZURE_SEARCH_KEY"))
        )

    def upload(self, chunks, embeddings):
        docs = []
        for chunk, emb in zip(chunks, embeddings):
            docs.append({
                "id": str(uuid.uuid4()),
                "content": chunk["content"],
                "embedding": emb.tolist()
            })
        self.client.upload_documents(docs)
        print(f"[AZURE SEARCH] Uploaded {len(docs)} documents")
    def search(self, query_text, query_embedding, top_k=20):
     results = self.client.search(
        search_text=query_text,   # 🔥 hybrid search

        vector_queries=[{
            "kind": "vector",
            "vector": query_embedding.tolist(),
            "fields": "embedding",
            "k": 50   # retrieve more for better recall
        }],

        top=top_k
    )

     return [r["content"] for r in results]