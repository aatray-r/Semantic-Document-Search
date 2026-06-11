# core/chunker.py
# Reads files from a folder and splits their text into small overlapping chunks.
# Supports: PDF, DOCX, TXT, PPTX

import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Text extractors, one per file type ───────────────────────────────────────

def extract_pdf(path):
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    # Join text from all pages into one string
    return "\n".join(page.get_text() for page in doc)

def extract_docx(path):
    from docx import Document
    doc = Document(path)
    # Each paragraph is one item; join them all
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def extract_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_pptx(path):
    from pptx import Presentation
    prs = Presentation(path)
    text = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                text.append(shape.text_frame.text)
    return "\n".join(text)

# Map file extension → extractor function
EXTRACTORS = {
    ".pdf":  extract_pdf,
    ".docx": extract_docx,
    ".txt":  extract_txt,
    ".pptx": extract_pptx,
}

# ── Main function ─────────────────────────────────────────────────────────────

def get_chunks_from_folder(folder_path, chunk_size, chunk_overlap):
    """
    Walk through a folder, extract text from each supported file,
    split into chunks, and return a flat list of chunk dicts.

    Each chunk dict looks like:
    { "id": "filename::chunk_3", "text": "...", "source": "paper.pdf" }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try splitting on paragraphs first, then sentences, then words
        separators=["\n\n", "\n", ".", " ", ""],
    )

    all_chunks = []

    for filename in os.listdir(folder_path):
        ext = os.path.splitext(filename)[1].lower()

        # Skip files we don't support
        if ext not in EXTRACTORS:
            continue

        filepath = os.path.join(folder_path, filename)

        try:
            text = EXTRACTORS[ext](filepath)
        except Exception as e:
            print(f"  [chunker] Could not read '{filename}': {e}")
            continue

        # Split the full text into smaller chunks
        raw_chunks = splitter.split_text(text)

        for i, chunk_text in enumerate(raw_chunks):
            all_chunks.append({
                "id":     f"{filename}::chunk_{i}",  # unique ID for ChromaDB
                "text":   chunk_text,
                "source": filename,
            })

        print(f"  [chunker] {filename} → {len(raw_chunks)} chunks")

    return all_chunks
