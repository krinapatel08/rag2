from datetime import datetime

W1, W2, W3, W4 = 0.5, 0.2, 0.2, 0.1

def recency(uploaded_at):
    days = (datetime.now() - uploaded_at).days
    return max(0, 1 - days / 365)

def hierarchy(section):
    if section.lower() in ["definitions", "overview"]:
        return 1.0
    return 0.0






def adjacency_boost(i, nodes, position_key="position"):
    """Calculate adjacency boost: if chunk is relevant, boost adjacent chunks"""
    boost = 0.0
    
    if len(nodes) == 0:
        return boost
    
    current_doc = nodes[i].metadata.get("doc_id", "")
    current_pos = nodes[i].metadata.get(position_key, i)
    
    # Check if adjacent chunks exist and are in the same document
    if i > 0:
        prev_doc = nodes[i-1].metadata.get("doc_id", "")
        prev_pos = nodes[i-1].metadata.get(position_key, i-1)
        # Boost if same document and positions are adjacent (or close)
        if current_doc == prev_doc:
            if position_key in nodes[i].metadata and position_key in nodes[i-1].metadata:
                if abs(current_pos - prev_pos) == 1:
                    boost += 0.5
            else:
                # If no position metadata, assume adjacent if in same doc
                boost += 0.5
    
    if i < len(nodes) - 1:
        next_doc = nodes[i+1].metadata.get("doc_id", "")
        next_pos = nodes[i+1].metadata.get(position_key, i+1)
        # Boost if same document and positions are adjacent (or close)
        if current_doc == next_doc:
            if position_key in nodes[i].metadata and position_key in nodes[i+1].metadata:
                if abs(next_pos - current_pos) == 1:
                    boost += 0.5
            else:
                # If no position metadata, assume adjacent if in same doc
                boost += 0.5
    
    return boost

def rerank(nodes):
    reranked = []

    for i, node in enumerate(nodes):
        sim = node.score
        meta = node.metadata

        # Calculate adjacency boost
        adj_boost = adjacency_boost(i, nodes)

        final_score = (
            sim * W1 +
            recency(meta["uploaded_at"]) * W2 +
            hierarchy(meta["section"]) * W3 +
            adj_boost * W4
        )

        reranked.append((final_score, node))

    reranked.sort(key=lambda x: x[0], reverse=True)
    return reranked
