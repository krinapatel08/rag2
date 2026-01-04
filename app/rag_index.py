# rag_index.py
from llama_index.core import VectorStoreIndex, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from qdrant_client import QdrantClient
from datetime import datetime

# Chunks with required metadata
chunks = [
    Document(
        text="This is a test policy chunk.",
        metadata={"doc_id": "1", "uploaded_at": datetime.now(), "section": "General"}
    )
]

client = QdrantClient(":memory:")
vector_store = QdrantVectorStore(client=client, collection_name="policy_chunks")
embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")

index = VectorStoreIndex.from_documents(
    documents=chunks,
    vector_store=vector_store,
    embed_model=embed_model
)

def build_index(_chunks):
    # For main.py usage
    return VectorStoreIndex.from_documents(
        documents=_chunks,
        vector_store=vector_store,
        embed_model=embed_model
    )
