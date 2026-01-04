# app/rag_verify.py

def verify_citation(citation, all_chunks):
    """
    Deterministic verification:
    Check if text_span literally exists in source document
    """

    source_doc = citation["source"]["document"]
    span = citation["source"]["text_span"].strip().lower()

    for chunk in all_chunks:
        if chunk.doc_id != source_doc:
            continue

        chunk_text = chunk.text.lower()

        if span in chunk_text:
            return {
                "found": True,
                "matched_text": span[:200],
                "context": chunk.text[:500],
                "confidence": 1.0
            }

    return {
        "found": False,
        "matched_text": None,
        "context": None,
        "confidence": 0.0
    }
