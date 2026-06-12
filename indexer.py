import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = "./docs"
VECTOR_STORE_PATH = "./vector_store.json"
model = SentenceTransformer("all-MiniLM-L6-v2")

def chunk_text(text, chunk_size=80, overlap=15):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

all_chunks = []
for fname in os.listdir(DOCS_DIR):
    if fname.endswith(".md") or fname.endswith(".txt"):
        with open(f"{DOCS_DIR}/{fname}", encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        for c in chunks:
            all_chunks.append({"source": fname, "text": c})
        print(f"  Indexed {len(chunks)} chunks from {fname}")

print(f"\nEmbedding {len(all_chunks)} chunks...")
texts = [c["text"] for c in all_chunks]
embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

store = {
    "chunks": all_chunks,
    "embeddings": embeddings.tolist()
}

with open(VECTOR_STORE_PATH, "w") as f:
    json.dump(store, f)

print(f"\nDone! vector_store.json saved with {len(all_chunks)} chunks.")