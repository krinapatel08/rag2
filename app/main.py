from fastapi import FastAPI, Query
from app.ocr import extract_text_from_scanned_pdf
from app.chunking import sliding_window_chunk, semantic_chunk
import os
from app.rag_index import build_index
from app.rag_context import build_context
from app.rag_rerank import rerank

# Build your index somewhere before using it
from app.rag_index import index, chunks, build_index

index = build_index(chunks)



app = FastAPI()

PDF_DIR = "data/PDF"

@app.get("/test-chunking")
def test_chunking(strategy: str = Query("sliding")):
    all_chunks = []
    pdf_summary = {}

    for file_name in os.listdir(PDF_DIR):
        if file_name.endswith(".pdf"):
            pdf_path = os.path.join(PDF_DIR, file_name)

            document = extract_text_from_scanned_pdf(pdf_path)

            if strategy == "semantic":
                chunks = semantic_chunk(document)
            else:
                chunks = sliding_window_chunk(document)

            pdf_summary[file_name] = len(chunks)
            all_chunks.extend(chunks)

    return {
        "total_pdfs": len(pdf_summary),
        "chunks_per_pdf": pdf_summary,
        "total_chunks": len(all_chunks),
        "sample_chunk": all_chunks[0].text[:500] if all_chunks else ""
    }

@app.get("/rag")
def rag(query: str):
    retriever = index.as_retriever(similarity_top_k=10)
    nodes = retriever.retrieve(query)

    reranked = rerank(nodes)
    context = build_context(reranked)

    return {
        "context_preview": context[:1000],
        "chunks_used": len(reranked)
    }
