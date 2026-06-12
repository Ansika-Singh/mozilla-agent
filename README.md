# Know Your Docs — Agni AI Edition
**Team Dynamite Boosters | Mozilla.ai Hackathon**

> An intelligent agent that answers questions from private local documents first, then reaches out to the public internet only when needed — built on Mozilla's encoderfile + llamafile stack.

---

## What We Built

A **local-first RAG agent** for Indian home design and Vastu Shastra, powered by the Agni AI private knowledge base. The agent:

- Always searches **private local docs first** — zero internet for internal knowledge
- Falls back to **web search automatically** when local confidence < 0.45
- Uses **cosine similarity scoring** to decide routing — not keyword matching
- **Injects both local and web context** into the LLM prompt for hybrid answers
- Runs **100% locally** — no cloud APIs, no data leaves your machine

---

## Demo

```
Query: Where should I place my bed for good sleep?
🔍 Searching local docs... Found 3 chunks (confidence: 0.74)
✅ High confidence — using local docs only
🤖 Answer: According to our Agni AI knowledge base, place your bed
   with its head towards South or East for good sleep according to Vastu.

Query: What is the Vastu score for a Northeast kitchen?
🔍 Searching local docs... Found 3 chunks (confidence: 0.81)
✅ High confidence — using local docs only
🤖 Answer: The Vastu score for a Northeast kitchen is -15 (fire-water conflict).

Query: What are modern Indian interior design trends in 2025?
🔍 Searching local docs... Found 3 chunks (confidence: 0.38)
🌐 Low confidence — searching web... Got 4 web results
🤖 Answer: Based on current web sources, modern Indian homes in 2025 are
   embracing biophilic design, multifunctional furniture, and smart home
   integration with voice-controlled systems.

Query: How does Vastu kitchen placement compare to modern design trends?
🔍 Searching local docs... Found 3 chunks (confidence: 0.52)
✅ High confidence — using local docs only
   [also pulls web for comparison]
🤖 Answer: According to our Agni AI knowledge base, the kitchen should
   ideally be in the Southeast (Agni corner). Based on web sources,
   modern Indian design trends align well with this — Southeast kitchens
   maximise morning light...
```

---

## Architecture

```
User Query
    ↓
SentenceTransformer (all-MiniLM-L6-v2)    ← encoderfile equivalent
    ↓ embed query
Cosine Similarity Search → vector_store.json
    ↓ top 3 chunks + confidence score
Confidence ≥ 0.45?
    YES → local docs only
    NO  → DuckDuckGo Web Search (ddgs)     ← ddgs-mcp-server equivalent
    ↓
Build unified prompt:
  [local context] + [web context if any]   ← KEY FIX: both injected
    ↓
Qwen 3.5 0.8B via llamafile               ← llamafile ✅
    ↓
Natural language answer with source citations
```

---

## Mozilla Stack Mapping

| Component | Official Tool | Our Implementation | Reason |
|---|---|---|---|
| Embeddings | `encoderfile` binary | `all-MiniLM-L6-v2` via sentence-transformers | Same model, Python API |
| LLM Generation | `llamafile` (Gemma 4B) | `llamafile` running Qwen 3.5 0.8B | ✅ Direct llamafile |
| Web Search | `ddgs-mcp-server` | `duckduckgo_search` Python library | Same engine, no daemon needed |
| Tool Manager | `mcpd` daemon | Custom Python routing in `agent/main.py` | `mcpd` requires Homebrew (unavailable on Windows) |
| Orchestrator | `tinyagent` | Custom agent loop | Tighter control over context injection |

> **Note on Windows compatibility:** `mcpd` installs via Homebrew which is not available on Windows. We replicated the same tool-routing architecture directly in Python — same confidence-based logic, same ddgs web search, same llamafile generation.

---

## What Makes This Different

### 1. Confidence-Based Routing (not keyword matching)
The agent uses **cosine similarity scores** from the vector search to decide routing. A single threshold (0.45) applies consistently across all queries — no hardcoded keywords, no fragile rules.

### 2. Proper Hybrid Context Injection
Both local docs and web results are injected into the LLM prompt together. The model synthesises them and cites each source — "According to our Agni AI knowledge base..." vs "Based on current web sources...".

### 3. Real Domain Corpus
We replaced the sample payment docs with a real **Agni AI knowledge base** covering:
- Vastu Shastra scoring system (room × direction matrices)
- Indian interior design guidelines
- Room-by-room placement rules (bedroom, kitchen, entrance, pooja room)
- Color guidelines by compass direction
- Modern Indian design trends 2025

### 4. Evaluated Against a Domain-Specific Test Suite
11 questions across 4 categories (local-only, external-only, hybrid, negative) — run `eval/run_eval.py` for full scores.

---

## Setup

### Prerequisites
- Python 3.11+
- llamafile binary (Qwen or Gemma) — [download here](https://github.com/Mozilla-Ocho/llamafile)

### Install
```bash
pip install sentence-transformers numpy requests duckduckgo_search pyyaml flask
```

### Start llamafile
```bash
# Windows
.\qwen.exe --port 8086 --server

# Linux/Mac
./qwen.llamafile --port 8086
```

### Index your docs
```bash
python indexer.py
```

### Run the agent
```bash
python agent/main.py "Where should I place my bed for good sleep?"
python agent/main.py "What is the Vastu score for Northeast kitchen?"
python agent/main.py "What are modern Indian interior design trends in 2025?"
```

### Run evaluation
```bash
python eval/run_eval.py --verbose
```

---

## Project Structure

```
hackathon/
├── agent/
│   └── main.py              ← Agent: routing + context injection + LLM call
├── eval/
│   ├── questions.yaml        ← 11 domain-specific test questions
│   ├── run_eval.py           ← Scoring: routing accuracy + keyword coverage
│   └── report.json           ← Auto-generated eval report
├── docs/
│   └── agni_ai.md            ← Private Agni AI knowledge base
├── indexer.py                ← Chunk + embed docs into vector store
├── vector_store.json         ← Local embeddings (auto-generated)
└── README.md
```

---

## Corpus: Agni AI Knowledge Base

Our private corpus covers Indian home design — a domain where private knowledge (proprietary Vastu scoring, room placement rules) genuinely cannot be found on the internet, while public knowledge (2025 trends, modern aesthetics, green building) must be fetched live. This makes it a realistic test case for local-first RAG.

---

## Resources

- [encoderfile docs](https://docs.mozilla.ai/encoderfile/)
- [llamafile quickstart](https://docs.mozilla.ai/llamafile/getting-started/quickstart)
- [mcpd docs](https://mozilla-ai.github.io/mcpd/)
- [duckduckgo_search](https://github.com/deedy5/duckduckgo_search)
