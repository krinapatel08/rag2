# app/rag_citations.py

from difflib import SequenceMatcher

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def classify_claim(claim: str, source_text: str):
    """
    Strict classification:
    - quote: claim text appears almost verbatim
    - paraphrase: same meaning, wording changed
    - inference: conclusion not explicitly written
    """
    claim_lower = claim.lower().strip()
    source_lower = source_text.lower().strip()
    
    # Check if claim is a substring (exact quote)
    if claim_lower in source_lower:
        # Calculate similarity for confidence
        score = similarity(claim, source_text)
        return "quote", round(max(score, 0.9), 2)
    
    # Otherwise use similarity-based classification
    score = similarity(claim, source_text)

    if score >= 0.85:
        return "quote", round(score, 2)
    elif score >= 0.6:
        return "paraphrase", round(score, 2)
    else:
        return "inference", round(score, 2)


def extract_citations_from_nodes(reranked_nodes, max_claims=5):
    """
    Extract claims ONLY from node text.
    One claim per node → safe & verifiable.
    """

    citations = []

    for _, node in reranked_nodes[:max_claims]:
        text = node.text.strip()
        if len(text) < 50:
            continue

        # Simple factual claim extraction (first sentence)
        claim = text.split(".")[0].strip()
        if len(claim) < 15:
            continue

        claim_type, confidence = classify_claim(claim, text)

        # Ensure text_span is 50-200 chars
        text_span = text[:200]
        if len(text_span) < 50:
            text_span = text[:50] if len(text) >= 50 else text
        
        # Handle pages - can be list or single value
        pages = node.metadata.get("pages") or node.metadata.get("page")
        if isinstance(pages, list) and len(pages) > 0:
            page_value = pages[0] if len(pages) == 1 else pages
        else:
            page_value = pages if pages else 1
        
        citation = {
            "claim": claim,
            "type": claim_type,
            "confidence": confidence,
            "source": {
                "document": node.metadata["doc_id"],
                "page": page_value if not isinstance(page_value, list) else page_value[0],
                "pages": page_value if isinstance(page_value, list) else [page_value],
                "section": node.metadata.get("section", "unknown"),
                "text_span": text_span
            }
        }

        citations.append(citation)

    return citations
