# 🧠 NeuroSearch Brain
### Autonomous Research Intelligence System

A locally-running, GPU-accelerated knowledge brain that autonomously scrapes research papers, ingests them into a real neural architecture, and visualises neuron firing in 3D — **zero API keys, zero cloud**.

---

## ⚡ Quick Start

```bash
# 1. Clone / copy this folder anywhere
cd neurosearch

# 2. Run the launcher (auto-installs all deps)
python start.py

# 3. Open http://localhost:8765
```

> **RTX 4050 users**: Install PyTorch with CUDA first for full GPU acceleration:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```
> Then run `python start.py` — it will detect your GPU automatically.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    NEUROSEARCH BRAIN                        │
├────────────────┬────────────────┬───────────────────────────┤
│   SCRAPING     │  NEURAL CORE   │       VISUALISATION       │
│                │                │                           │
│  arXiv API     │  TF-IDF        │  Three.js 3D neuron map   │
│  Semantic Sch. │  ↓             │  (WebGL, GPU-rendered)    │
│  Europe PMC    │  LSA (SVD)     │                           │
│                │  ↓             │  D3.js Force-graph        │
│  PyMuPDF       │  N=128 neurons │  (knowledge graph)        │
│  (PDF extract) │  ↓             │                           │
│                │  Hopfield      │  Real-time WebSocket      │
│  SQLite store  │  recall (GPU)  │  firing animations        │
│                │  ↓             │                           │
│                │  Hebbian graph │  Particle burst system    │
└────────────────┴────────────────┴───────────────────────────┘
```

### How the Brain Actually Works

**Layer 1 — Sparse Representation**
Every paper is tokenised into TF-IDF vectors (up to 15,000 vocabulary terms, bigrams included). This is the raw "sensory input."

**Layer 2 — Semantic Compression (the neurons)**
Truncated SVD (LSA) compresses sparse vectors into 128 latent dimensions. Each dimension = one **neuron** = one abstract semantic concept. The decomposition finds patterns like "this neuron fires for anything involving attention mechanisms" without being told what attention is.

**Layer 3 — Associative Memory (Hopfield recall)**
The embedding matrix lives on your RTX 4050 as a GPU tensor. Query recall is a dot-product over the full memory bank — exactly how Modern Hopfield Networks retrieve associated memories.

**Layer 4 — Hebbian Knowledge Graph**
Concepts that co-occur within an 8-word window have their edge weight strengthened (`w = w * 0.98 + 1.0`). Weights decay over time so stale associations fade. The result is a living graph that strengthens connections the more the brain reads about a topic.

**Continual Learning**
Every new paper triggers a full LSA refit on the complete corpus. The brain's representations sharpen as knowledge accumulates — concepts that were fuzzy with 5 papers become crisp at 50.

---

## 🎮 Features

| Feature | Detail |
|---|---|
| **Multi-source scraping** | arXiv, Semantic Scholar, Europe PMC simultaneously |
| **PDF download + extraction** | PyMuPDF extracts full text (up to 30 pages) |
| **Fallback to abstract** | If PDF fails, ingests title + abstract |
| **Persistent memory** | Brain auto-saves after every paper; restores on restart |
| **3D neuron visualisation** | Fibonacci sphere layout, cluster-coloured, live firing animation |
| **Knowledge graph** | D3.js force simulation, interactive, zoom/drag |
| **Associative recall** | Type a concept, the brain finds related papers from memory |
| **Real-time console** | WebSocket stream of every internal operation |
| **GPU acceleration** | CUDA tensors for Hopfield recall (RTX 4050 ready) |

---

## 🗂️ File Structure

```
neurosearch/
├── start.py          ← Run this first
├── app.py            ← FastAPI server + pipeline orchestrator
├── brain.py          ← Neural architecture (LSA + Hopfield + Hebbian)
├── scraper.py        ← Multi-source paper scraper + PDF extractor
├── db.py             ← SQLite persistence for papers + search history
├── index.html        ← Full UI (Three.js + D3.js)
├── requirements.txt  ← Dependencies
├── brain_data/       ← Auto-created: brain state files
│   ├── state.pkl
│   ├── embeddings.npy
│   ├── vectorizer.pkl
│   ├── lsa.pkl
│   └── graph.graphml
└── papers/           ← Downloaded PDFs live here
```

---

## 🌍 How to Make This the World's Best

Here is a genuine technical roadmap, in order of impact:

### Tier 1 — Immediate wins (days of work)

**1. Replace LSA with a real Sentence Transformer (local)**
```
pip install sentence-transformers
model = SentenceTransformer('all-MiniLM-L6-v2')  # runs on your RTX 4050, no API
```
This gives you 384-dimensional semantic embeddings that understand *meaning*, not just word co-occurrence. The difference in recall quality is enormous.

**2. Add FAISS for GPU-accelerated similarity search**
```
pip install faiss-gpu
index = faiss.IndexFlatIP(384)  # inner product on GPU
```
With 100,000 papers this searches in milliseconds instead of seconds.

**3. Expand sources**
- **bioRxiv/medRxiv**: Free API at `api.biorxiv.org`
- **CORE.ac.uk**: 200M open-access papers, free API
- **OpenAlex**: 250M works, free REST API, no key needed
- **Unpaywall**: Finds legal open-access PDFs for any DOI

**4. Better PDF parsing**
Replace PyMuPDF with `nougat` (Meta's neural PDF parser) for LaTeX-heavy papers. It understands equations, tables, figures.

### Tier 2 — Architecture upgrades (weeks)

**5. Graph Neural Network over the knowledge graph**
Instead of PageRank for importance, train a GNN (PyTorch Geometric) on your Hebbian graph. Each concept node gets embeddings that encode its *structural role* in the knowledge network — a concept that bridges two clusters is more important than a hub within one cluster.

**6. Topic modelling with BERTopic**
```
pip install bertopic
```
BERTopic finds coherent topics from your embedding space and labels them automatically. Each paper gets a topic assignment; the 3D view can colour by discovered topic.

**7. Citation graph**
Semantic Scholar's API returns reference lists. Build a directed citation graph. Run PageRank on it. Papers with high citation-PageRank are the *foundational* papers — surface these prominently.

**8. Temporal knowledge evolution**
Track how concepts emerge and evolve over time. Plot concept frequency as a time series. The brain can show you "attention mechanism went from niche to dominant between 2017-2020."

### Tier 3 — What makes it genuinely world-class (months)

**9. Local LLM for synthesis (no API key)**
```
pip install llama-cpp-python  # runs Llama-3 on your RTX 4050
```
After ingesting 50+ papers on a topic, prompt the local LLM with the top-K paper abstracts and ask it to synthesise a literature review. The brain generates its own understanding.

**10. Continual Hebbian online learning (no refit)**
Replace the full LSA refit with online Hebbian updates to the weight matrix:
```
W += lr * (neuron_activation @ neuron_activation.T - W)
```
This is biologically accurate and eliminates the O(N²) refit cost. The brain learns incrementally, just like biological memory.

**11. Attention-based concept extraction**
Instead of TF-IDF for concept extraction, use transformer attention weights. The concepts a model "attends to" are semantically richer than the most frequent words.

**12. Knowledge graph completion**
Train a TransE/RotatE model on your Hebbian graph to predict *missing edges*. The brain discovers relationships between concepts it's never seen co-occur — genuine inference.

**13. Active learning loop**
The brain tracks which concepts it knows least about (high uncertainty = few neighbours in the graph). It automatically queues searches for those gaps and runs them on a schedule. The system grows its own knowledge autonomously.

**14. Distributed scraping with Playwright**
Some papers are behind soft paywalls (HTML rendering). Use `playwright` to render JavaScript-heavy pages and extract full text — massively expands accessible content.

---

## 🧹 Reset

To wipe everything and start fresh:
```bash
# In the UI — click brain stats area (hidden reset)
# Or via API:
curl -X DELETE http://localhost:8765/brain/reset
```

---

## 📡 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Frontend UI |
| `/search` | POST | Start research pipeline |
| `/papers` | GET | All ingested papers |
| `/brain/stats` | GET | Brain metrics |
| `/brain/graph` | GET | Knowledge graph data |
| `/brain/neurons` | GET | Neuron layout + connections |
| `/brain/recall` | POST | Associative memory query |
| `/brain/reset` | DELETE | Wipe all data |
| `/ws` | WS | Real-time event stream |

---

*NeuroSearch Brain — built for local sovereignty over knowledge.*
