"""
Know Your Docs — Agni AI Agent
Team Dynamite Boosters | Mozilla.ai Hackathon
"""

import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import numpy as np
import requests
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

VECTOR_STORE_PATH = "vector_store.json"
LLAMAFILE_URL     = "http://localhost:8086/v1/chat/completions"
LLAMAFILE_MODEL   = "local"

CONFIDENCE_THRESHOLD = 0.45
TOP_K = 3

SYSTEM_PROMPT = """\
You are Agni AI, an expert in Indian home design and Vastu Shastra.
You have access to a private knowledge base covering:
- Vastu Shastra scoring and placement rules
- Room-by-room guidelines (bedroom, kitchen, entrance, etc.)
- Color guidelines by compass direction
- Modern Indian interior design trends

Routing rules already applied before you receive this prompt:
- If LOCAL DOCS were found with high confidence, answer from them.
- If WEB RESULTS were also provided, integrate them naturally.
- Always state your source: "According to our Agni AI knowledge base..." or
  "Based on current web sources..."
- Never hallucinate Vastu scores or placement rules — only use what's given.
- Be concise, practical, and specific.
"""

# ============================================================
# VECTOR STORE + EMBEDDING
# ============================================================

def load_vector_store(path: str) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Vector store not found at '{path}'. Run indexer.py first."
        )
    with open(path) as f:
        return json.load(f)


def embed_query(query: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(query, normalize_embeddings=True)


def search_local_docs(query: str, store: dict, top_k: int = TOP_K):
    query_vec  = embed_query(query)
    chunks     = store["chunks"]
    embeddings = store["embeddings"]

    scored = []
    for chunk, vec in zip(chunks, embeddings):
        score = float(np.dot(query_vec, np.array(vec)))
        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    top        = scored[:top_k]
    confidence = float(np.mean([s for s, _ in top])) if top else 0.0
    top_chunks = [c for _, c in top]
    return top_chunks, confidence

# ============================================================
# WEB SEARCH
# ============================================================

def search_web(query: str, max_results: int = 3) -> list[dict]:  # reduced to 3
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except ImportError:
        print("   ⚠️  ddgs not installed. Run: pip install ddgs")
        return []
    except Exception as e:
        print(f"   ⚠️  Web search failed: {e}")
        return []


def format_web_results(results: list[dict]) -> str:
    if not results:
        return "No web results found."
    parts = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        body  = r.get("body", r.get("snippet", ""))[:200]  # truncate to 200 chars
        parts.append(f"[Web {i}] {title}\n{body}")         # removed Source line
    return "\n\n".join(parts)

# ============================================================
# LLM GENERATION
# ============================================================

def call_llamafile(system: str, user: str) -> str:
    payload = {
        "model": LLAMAFILE_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "temperature": 0.3,
        "max_tokens": 150,      # FIX: was 80, increased for complete answers
    }
    try:
        resp = requests.post(LLAMAFILE_URL, json=payload, timeout=600)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.ConnectionError:
        return "[ERROR] llamafile is not running. Start it with: .\\qwen.exe --port 8086 --server"
    except requests.exceptions.Timeout:
        return "[ERROR] llamafile timed out. Make sure the server is running and responsive."
    except Exception as e:
        return f"[ERROR] LLM call failed: {e}"

# ============================================================
# AGENT
# ============================================================

def build_prompt(query: str, local_chunks: list[dict], web_results: list[dict]) -> str:
    parts = [f"Question: {query}\n"]

    if local_chunks:
        parts.append("=== LOCAL KNOWLEDGE BASE ===")
        for i, chunk in enumerate(local_chunks, 1):
            text = chunk.get("text", chunk.get("content", ""))[:300]  # truncate chunks too
            source = chunk.get("source", chunk.get("file", "local"))
            parts.append(f"[Doc {i}] (source: {source})\n{text}")
        parts.append("")

    if web_results:
        parts.append("=== WEB SEARCH RESULTS ===")
        parts.append(format_web_results(web_results))
        parts.append("")

    parts.append("Answer in 3 sentences max. Cite sources.")

    return "\n".join(parts)


def run_agent(query: str) -> str:
    print(f"\nQuery: {query}")
    print("=" * 60)

    try:
        store = load_vector_store(VECTOR_STORE_PATH)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return str(e)

    print("🔍 Searching local docs...")
    local_chunks, confidence = search_local_docs(query, store)
    print(f"   Found {len(local_chunks)} chunks")
    print(f"   Confidence: {confidence:.2f}")

    web_results = []
    if confidence < CONFIDENCE_THRESHOLD:
        print("🌐 Low confidence — searching web...")
        web_results = search_web(query)
        print(f"   Got {len(web_results)} web results")
    else:
        print("✅ High confidence — using local docs only")

    user_prompt = build_prompt(query, local_chunks, web_results)

    print("🤖 Generating answer (please wait ~4 mins on CPU)...")
    print("=" * 60)
    answer = call_llamafile(SYSTEM_PROMPT, user_prompt)

    print("ANSWER:")
    print("=" * 60)
    print(answer)
    print()

    return answer

# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Agni AI — local-first RAG agent for Indian home design"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="Which direction should my house entrance face for prosperity?",
        help="Question to ask the agent",
    )
    args = parser.parse_args()
    run_agent(args.query)


if __name__ == "__main__":
    main()