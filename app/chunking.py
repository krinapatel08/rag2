import re
from app.models import Chunk, Document
from typing import List

# --- Helper 1: Calculate Page Numbers (Required for precise metadata in Tasks 2 & 4) ---
def _get_chunk_pages(document: Document, start_char: int, end_char: int) -> List[int]:
    """Estimates the page number(s) a chunk spans based on character position."""
    if not document.pages:
        return [1]
        
    total_chars = len(document.text)
    num_pages = len(document.pages)
    
    if num_pages > 0:
        chars_per_page = total_chars / num_pages
        
        # Calculate the starting and ending page index
        start_page_idx = int(start_char / chars_per_page)
        end_page_idx = int(end_char / chars_per_page)
        
        # Correct indices and return the list of page numbers covered by the chunk
        start_page = document.pages[max(0, min(start_page_idx, num_pages - 1))]
        end_page = document.pages[max(0, min(end_page_idx, num_pages - 1))]
        
        return list(range(start_page, end_page + 1))
        
    return [1]

# --- Helper 2: Find a structural break point ---
# This pattern matches the start of a new list item, rule, or table line.
STRUCTURAL_PATTERN = re.compile(r'(\n\d+\.|\n[A-Z][A-Z\s]+[:.]|\n\s*\|)')

# --- Helper 3: Check if position is inside a table ---
def _is_in_table(text: str, pos: int) -> bool:
    """Check if position is inside a table (markdown table)"""
    # Look for table markers (pipes) nearby
    start = max(0, pos - 200)
    end = min(len(text), pos + 200)
    area = text[start:end]
    
    # Count pipe characters - tables have multiple pipes per line
    lines = area.split('\n')
    pipe_count = sum(line.count('|') for line in lines)
    return pipe_count >= 3  # At least 3 pipes suggests a table

# --- Helper 4: Find table boundaries ---
def _find_table_end(text: str, start_pos: int) -> int:
    """Find the end of a table starting at start_pos"""
    # Look for the end of table (empty line or non-table line)
    pos = start_pos
    in_table = False
    consecutive_table_lines = 0
    
    while pos < len(text):
        # Check current line
        line_end = text.find('\n', pos)
        if line_end == -1:
            line_end = len(text)
        
        line = text[pos:line_end]
        pipe_count = line.count('|')
        
        if pipe_count >= 2:  # Table line
            in_table = True
            consecutive_table_lines += 1
            pos = line_end + 1
        elif in_table and consecutive_table_lines > 0:
            # End of table
            return pos
        else:
            pos = line_end + 1
            if pos >= len(text):
                break
    
    return pos

# -------- Strategy A: Sliding Window (SIMPLIFIED & COMPLIANT) --------
def sliding_window_chunk(document: Document, size: int = 500, overlap: int = 100) -> List[Chunk]:
    text = document.text
    chunks = []
    start = 0
    pos = 0

    while start < len(text):
        end = min(start + size, len(text))
        
        # 1. Look ahead for safe break to maintain structural integrity
        lookahead_start = max(0, end - overlap)
        lookahead_end = min(len(text), end + overlap)
        lookahead_area = text[lookahead_start:lookahead_end]
        
        # Find the end of the nearest *sentence* or *structural unit*
        # Extend to next sentence end (most common safe break)
        if end < len(text):
            sentence_end = re.search(r'[.!?]\s+', text[end:])
            if sentence_end and sentence_end.start() < overlap:
                end = min(end + sentence_end.end(), len(text))
            
            # Check if the break is inside a table - extend to table end
            elif _is_in_table(text, end):
                table_end = _find_table_end(text, end - 100)  # Start looking a bit before
                if table_end > end and table_end - end < size * 2:  # Reasonable extension
                    end = min(table_end, len(text))
            # Check if the break is inside a list/rule and adjust
            elif re.search(STRUCTURAL_PATTERN, lookahead_area):
                # Try to extend to the next natural paragraph break
                para_break = text[end:].find('\n\n')
                if para_break != -1 and para_break < size: # Limit extension
                    end = min(end + para_break, len(text))
                elif end < len(text):
                    end = min(end + 150, len(text)) # Small limited extension

        final_end = min(end, len(text))
        final_chunk_text = text[start:final_end].strip()

        if not final_chunk_text:
            # Prevent infinite loop: ensure we advance
            new_start = max(start + 1, final_end - overlap)
            if new_start <= start:
                break
            start = new_start
            continue
        
        # 2. Metadata: Get Precise Page Number
        chunk_pages = _get_chunk_pages(document, start, final_end)

        chunks.append(
            Chunk(
                doc_id=document.doc_id.split('/')[-1].split('\\')[-1],
                text=final_chunk_text,
                pages=chunk_pages,
                section="policy",
                position=pos
            )
        )

        pos += 1
        # Prevent infinite loop: ensure we advance at least by (size - overlap)
        new_start = max(start + 1, final_end - overlap)
        if new_start >= len(text) or new_start <= start:
            break
        start = new_start

    return chunks


# -------- Strategy B: Semantic Chunking (SIMPLIFIED & COMPLIANT) --------
def semantic_chunk(document: Document) -> List[Chunk]:
    # Split by major breaks (paragraphs)
    paragraphs = re.split(r"(\n\s*\n+)", document.text)
    
    chunks = []
    pos = 0
    current_header = "General"
    current_group_text = ""
    current_group_start_pos = 0
    
    text_cursor = 0 # Track position for page calculation

    for i, part in enumerate(paragraphs):
        
        if not part.strip():
            text_cursor += len(part)
            continue
            
        is_header = part.isupper() or part.endswith("Policy") or re.match(r'^[A-Z][^.!?]*$', part)

        if is_header:
            # Finalize previous group when a new header starts
            if current_group_text:
                end_pos = text_cursor
                chunk_pages = _get_chunk_pages(document, current_group_start_pos, end_pos)
                
                chunks.append(
                    Chunk(
                        doc_id=document.doc_id.split('/')[-1].split('\\')[-1],
                        text=current_group_text, 
                        pages=chunk_pages,
                        section=current_header,
                        position=pos
                    )
                )
                pos += 1
            
            # Start new group
            current_header = part.strip()
            current_group_text = part.strip()
            current_group_start_pos = text_cursor
            
        else:
            # Append paragraph to the current group
            if current_group_text:
                current_group_text += part
            else:
                current_group_text = part.strip()
                current_group_start_pos = text_cursor
        
        text_cursor += len(part)

    # Add the last remaining group
    if current_group_text:
        chunk_pages = _get_chunk_pages(document, current_group_start_pos, text_cursor)
        
        chunks.append(
            Chunk(
                doc_id=document.doc_id.split('/')[-1].split('\\')[-1],
                text=current_group_text,
                pages=chunk_pages,
                section=current_header,
                position=pos
            )
        )

    return chunks


def chunk_document(document: Document, strategy: str = "sliding") -> List[Chunk]:
    if strategy == "sliding":
        return sliding_window_chunk(document)
    elif strategy == "semantic":
        return semantic_chunk(document)
    else:
        raise ValueError("Invalid chunking strategy")