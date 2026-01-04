from pathlib import Path
import fitz # PyMuPDF
import docx


def load_pdf(path: Path):
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        pages.append({
            "text": page.get_text(),
            "page": i + 1
        })
    return pages


def load_docx(path: Path):
    d = docx.Document(path)
    text = "\n".join(p.text for p in d.paragraphs)
    return [{"text": text, "page": 1}]


def load_txt(path: Path):
    return [{"text": path.read_text(encoding="utf-8"), "page": 1}]