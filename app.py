"""
NeuroSearch backend — FastAPI + WebSocket
Run: python app.py
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio, json, os, torch
from pathlib import Path

from brain   import ResearchBrain
from scraper import (search_arxiv, search_semantic_scholar, search_europe_pmc,
                     download_pdf, extract_text_from_pdf, extract_text_from_abstract)
from db      import (init_db, save_paper, update_paper_pdf, mark_ingested,
                     get_all_papers, get_stats, log_search, get_search_history)

app = FastAPI(title="NeuroSearch Brain")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ---------- startup ----------
init_db()
brain = ResearchBrain()

# ---------- WebSocket hub ----------
ws_clients: list[WebSocket] = []

async def broadcast(msg: dict):
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.remove(ws)

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    # send initial state
    await ws.send_json({
        "type":       "state",
        "stats":      get_stats(),
        "brain_size": len(brain.texts),
        "concepts":   len(brain.concept_freq),
        "cuda":       torch.cuda.is_available(),
        "device":     brain.device,
        "gpu_name":   torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "history":    get_search_history(),
    })
    try:
        while True:
            data = await ws.receive_json()
            if data.get("type") == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        if ws in ws_clients:
            ws_clients.remove(ws)

# ---------- serve frontend ----------
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# ---------- REST endpoints ----------
@app.post("/search")
async def start_search(body: dict):
    query       = (body.get("query") or "").strip()
    max_results = int(body.get("max_results", 15))
    sources     = body.get("sources", ["arxiv", "semantic_scholar"])

    if not query:
        return JSONResponse({"error": "No query"}, status_code=400)

    log_search(query)
    asyncio.create_task(_pipeline(query, max_results, sources))
    return {"status": "started", "query": query}

@app.get("/papers")
async def papers():
    return get_all_papers()

@app.get("/brain/graph")
async def graph():
    return brain.get_graph_data()

@app.get("/brain/neurons")
async def neurons():
    return brain.get_neuron_data()

@app.get("/brain/stats")
async def stats():
    return {
        "papers":      len(brain.texts),
        "concepts":    len(brain.concept_freq),
        "graph_nodes": len(brain.graph.nodes),
        "graph_edges": len(brain.graph.edges),
        "cuda":        torch.cuda.is_available(),
        "device":      brain.device,
        "gpu_name":    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
    }

@app.post("/brain/recall")
async def recall(body: dict):
    query   = body.get("query", "")
    results = brain.recall(query, top_k=8)
    pm      = {p['id']: p for p in get_all_papers()}
    return [{"paper": pm.get(pid, {"id": pid, "title": "Unknown"}), "score": sc}
            for pid, sc in results]

@app.delete("/brain/reset")
async def reset():
    """Nuclear option — wipes all brain data."""
    import shutil
    shutil.rmtree("brain_data", ignore_errors=True)
    shutil.rmtree("papers", ignore_errors=True)
    os.remove("research_brain.db") if os.path.exists("research_brain.db") else None
    Path("brain_data").mkdir(exist_ok=True)
    Path("papers").mkdir(exist_ok=True)
    init_db()
    # reinit brain
    global brain
    brain = ResearchBrain()
    return {"status": "reset complete"}

# ---------- pipeline ----------
async def _pipeline(query: str, max_results: int, sources: list[str]):
    phase = lambda p, m: broadcast({"type": "status", "phase": p, "msg": m})

    await phase("searching", f"🔍 Searching: \"{query}\"")

    all_papers = []

    if "arxiv" in sources:
        await phase("scraping", "📡 Querying arXiv…")
        all_papers += await search_arxiv(query, max_results)
        await broadcast({"type": "source_done", "source": "arxiv",
                         "count": len(all_papers)})

    if "semantic_scholar" in sources:
        await phase("scraping", "🔬 Querying Semantic Scholar…")
        s2 = await search_semantic_scholar(query, min(max_results, 10))
        all_papers += s2
        await broadcast({"type": "source_done", "source": "semantic_scholar",
                         "count": len(s2)})

    if "europe_pmc" in sources:
        await phase("scraping", "🧬 Querying Europe PMC…")
        pmc = await search_europe_pmc(query, 8)
        all_papers += pmc
        await broadcast({"type": "source_done", "source": "europe_pmc",
                         "count": len(pmc)})

    # deduplicate by title similarity (quick exact dedup)
    seen_titles = set()
    unique = []
    for p in all_papers:
        key = p['title'].lower()[:60]
        if key not in seen_titles:
            seen_titles.add(key)
            unique.append(p)
    all_papers = unique

    if not all_papers:
        await phase("error", "⚠️ No papers found. Try a broader query.")
        return

    await broadcast({
        "type":   "papers_found",
        "count":  len(all_papers),
        "papers": [{"id": p['id'], "title": p['title'],
                    "source": p['source'], "year": p.get('year','?'),
                    "authors": p.get('authors',[])} for p in all_papers]
    })

    await phase("downloading", f"📥 Downloading {len(all_papers)} papers…")

    for p in all_papers:
        save_paper(p)

    ingested = 0
    for i, paper in enumerate(all_papers):
        await broadcast({
            "type": "processing",
            "phase": "ingesting",
            "msg":  f"[{i+1}/{len(all_papers)}] {paper['title'][:70]}",
            "paper_id": paper['id'],
            "idx": i,
            "total": len(all_papers),
        })

        # Try PDF; fall back to abstract
        text = ""
        pdf_path = await download_pdf(paper)
        if pdf_path:
            update_paper_pdf(paper['id'], pdf_path)
            text = extract_text_from_pdf(pdf_path)

        if len(text.strip()) < 200:
            text = extract_text_from_abstract(paper)

        if not text.strip():
            continue

        await broadcast({"type": "status", "phase": "learning",
                         "msg": f"🧠 Ingesting into neural network…"})
        try:
            concepts, firing = brain.ingest(text, paper['id'])
            mark_ingested(paper['id'])
            ingested += 1

            await broadcast({
                "type":        "neuron_fire",
                "paper_id":    paper['id'],
                "paper_title": paper['title'],
                "concepts":    concepts[:12],
                "firing":      firing,
            })
            await asyncio.sleep(0.35)
        except Exception as e:
            await broadcast({"type": "error", "msg": f"Brain error: {e}"})

    # Final state push
    await broadcast({
        "type":       "complete",
        "msg":        f"✅ Ingested {ingested}/{len(all_papers)} papers. Brain size: {len(brain.texts)}",
        "stats":      get_stats(),
        "brain_size": len(brain.texts),
        "concepts":   len(brain.concept_freq),
    })
    await broadcast({"type": "graph_update",  "data": brain.get_graph_data()})
    await broadcast({"type": "neuron_update", "data": brain.get_neuron_data()})


# ---------- entry point ----------
if __name__ == "__main__":
    import uvicorn
    print("╔══════════════════════════════════════╗")
    print("║     NeuroSearch Brain  v1.0          ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  CUDA: {'✓ ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else '✗ (CPU mode)':30s}║")
    print(f"║  Papers in memory: {len(brain.texts):<20d}║")
    print(f"║  Concepts known:   {len(brain.concept_freq):<20d}║")
    print("╠══════════════════════════════════════╣")
    print("║  Open: http://localhost:8765         ║")
    print("╚══════════════════════════════════════╝")
    uvicorn.run(app, host="0.0.0.0", port=8765, reload=False)
