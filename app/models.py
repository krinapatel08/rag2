from dataclasses import dataclass
from typing import List

@dataclass
class Document:
    doc_id: str
    text: str
    pages: List[int]

@dataclass
class Chunk:
    doc_id: str
    text: str
    pages: List[int]
    section: str
    position: int
