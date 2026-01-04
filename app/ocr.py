import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
from app.models import Document

import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text_from_scanned_pdf(pdf_path: str):
    doc = fitz.open(pdf_path)
    full_text = ""
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

        text = pytesseract.image_to_string(img)
        if text.strip():
            full_text += f"\n{text}"
            pages.append(page_num + 1)

    return Document(
        doc_id=pdf_path.split("/")[-1],
        text=full_text.strip(),
        pages=pages
    )
