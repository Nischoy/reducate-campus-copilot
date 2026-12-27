import os
import pickle
import re
import pymupdf
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/syllabus.pdf"
INDEX_DIR = "data/index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 450      # words per chunk
CHUNK_OVERLAP = 80    # overlapping words


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\-]+", text.lower())


def build_chunks(pdf_path: str) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    chunks = []
    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        raw = clean_text(doc[page_idx].get_text("text"))
        if len(raw) < 120:
            continue
        words = raw.split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "id": len(chunks),
                "page": page_num,
                "text": chunk_text,
            })
            if end == len(words):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
    doc.close()
    return chunks


def main():
    os.makedirs(INDEX_DIR, exist_ok=True)
    print(f"Reading {PDF_PATH}...")
    chunks = build_chunks(PDF_PATH)
    print(f"Created {len(chunks)} chunks across PDF pages.")

    print(f"Loading embedding model: {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, os.path.join(INDEX_DIR, "faiss.index"))

    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)

    print(f"Saved FAISS, BM25, and chunk metadata to {INDEX_DIR}/")


if __name__ == "__main__":
    main()