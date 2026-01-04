import tiktoken
from typing import List, Tuple

enc = tiktoken.get_encoding("cl100k_base")

def _calculate_similarity(text1: str, text2: str) -> float:
    """Simple similarity check based on word overlap"""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    return len(intersection) / len(union) if union else 0.0

def _is_adjacent(node1, node2) -> bool:
    """Check if two nodes are adjacent chunks from the same document"""
    if node1.metadata.get("doc_id") != node2.metadata.get("doc_id"):
        return False
    pos1 = node1.metadata.get("position", -1)
    pos2 = node2.metadata.get("position", -1)
    return abs(pos1 - pos2) == 1

def build_context(reranked: List[Tuple[float, any]], max_tokens=4000):
    """
    Build context optimizing for:
    1. Ranking score (higher is better)
    2. Diversity (avoid similar content)
    3. Completeness (include adjacent chunks)
    """
    used_tokens = 0
    context = []
    selected_indices = set()
    
    # First pass: select high-scoring chunks with diversity
    for i, (score, node) in enumerate(reranked):
        if i in selected_indices:
            continue
            
        tokens = len(enc.encode(node.text))
        if used_tokens + tokens > max_tokens:
            # Try to fit smaller chunks if budget allows
            continue
        
        # Check diversity: skip if too similar to already selected chunks
        is_diverse = True
        for selected_idx in selected_indices:
            selected_node = reranked[selected_idx][1]
            similarity = _calculate_similarity(node.text, selected_node.text)
            if similarity > 0.7:  # Too similar, skip for diversity
                is_diverse = False
                break
        
        if is_diverse:
            context.append(node.text)
            used_tokens += tokens
            selected_indices.add(i)
    
    # Second pass: add adjacent chunks for completeness
    for i, (score, node) in enumerate(reranked):
        if i in selected_indices:
            continue
        
        # Check if this chunk is adjacent to any selected chunk
        is_adjacent_to_selected = False
        for selected_idx in selected_indices:
            selected_node = reranked[selected_idx][1]
            if _is_adjacent(node, selected_node):
                is_adjacent_to_selected = True
                break
        
        if is_adjacent_to_selected:
            tokens = len(enc.encode(node.text))
            if used_tokens + tokens <= max_tokens:
                context.append(node.text)
                used_tokens += tokens
                selected_indices.add(i)
    
    # Final pass: fill remaining budget with highest scoring chunks
    for i, (score, node) in enumerate(reranked):
        if i in selected_indices:
            continue
        
        tokens = len(enc.encode(node.text))
        if used_tokens + tokens > max_tokens:
            continue
        
        context.append(node.text)
        used_tokens += tokens
        selected_indices.add(i)
    
    return "\n\n".join(context)
