# src/preprocessor.py
"""
Text Preprocessing Pipeline
Handles loading and cleaning text from .txt and .pdf files.
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Clean raw text:
    - Remove excessive whitespace and newlines
    - Remove special characters but keep punctuation
    - Normalize spaces
    """
    # Replace multiple newlines with a single space
    text = re.sub(r'\n+', ' ', text)
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks for better retrieval.
    
    Args:
        text:       Full document text
        chunk_size: Number of words per chunk
        overlap:    Number of words to overlap between chunks
    
    Returns:
        List of text chunks
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_txt(filepath: str) -> str:
    """Load plain text file."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def load_pdf(filepath: str) -> str:
    """Load text from PDF using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        logger.warning("PyMuPDF not installed. Cannot load PDF files.")
        return ""
    except Exception as e:
        logger.error(f"Error loading PDF {filepath}: {e}")
        return ""


def load_documents(data_dir: str, chunk_size: int = 300, overlap: int = 50) -> List[Dict]:
    """
    Load all .txt and .pdf documents from a directory.
    
    Returns list of dicts:
        {
            'doc_id':   unique ID,
            'filename': original filename,
            'filepath': full path,
            'chunk_id': chunk index within document,
            'text':     cleaned chunk text
        }
    """
    data_path = Path(data_dir)
    documents = []
    doc_id = 0

    supported = {'.txt': load_txt, '.pdf': load_pdf}

    files = sorted([f for f in data_path.iterdir()
                    if f.suffix.lower() in supported])

    if not files:
        raise FileNotFoundError(f"No .txt or .pdf files found in {data_dir}")

    logger.info(f"Found {len(files)} document(s) in {data_dir}")

    for filepath in files:
        loader = supported[filepath.suffix.lower()]
        raw_text = loader(str(filepath))

        if not raw_text.strip():
            logger.warning(f"Empty content in {filepath.name} — skipping")
            continue

        cleaned = clean_text(raw_text)
        chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)

        for chunk_idx, chunk in enumerate(chunks):
            documents.append({
                'doc_id':   doc_id,
                'filename': filepath.name,
                'filepath': str(filepath),
                'chunk_id': chunk_idx,
                'text':     chunk
            })
            doc_id += 1

        logger.info(f"  Loaded '{filepath.name}' → {len(chunks)} chunk(s)")

    logger.info(f"Total chunks loaded: {len(documents)}")
    return documents
