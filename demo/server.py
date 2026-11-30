"""Anticipatory Commerce Live Demo Server.

Streams words into Agent.observe(word) via WebSockets or HTTP JSON API.
Runs standalone with FastAPI/Uvicorn or Python standard library http.server.
"""
import json
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import Agent
from search import search, load_catalogue

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, FileResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn

    app = FastAPI(title="Anticipatory Commerce AgentX Live Demo")

    # Load catalogue once at startup for O(1) product lookups during streaming
    CATALOGUE_BY_ID = {p["product_id"]: p for p in load_catalogue()}

    # Local tools stub for demo
    class DemoTools:
        def __init__(self):
            self.searches = 0
            self.history = []

        def search(self, query="", filters=None, k=5):
            self.searches += 1
            res = search(query, filters, k)
            self.history.append({"query": query, "filters": filters, "hits": len(res)})
            return res

        def record_search(self, n=1):
            self.searches += n

    INDEX_HTML = Path(__file__).resolve().parent / "index.html"

    @app.get("/")
    async def get_index():
        return FileResponse(INDEX_HTML)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        tools = DemoTools()
        agent = Agent(tools, strict_finish=True)
        agent.start("demo-stream")

        try:
            while True:
                data = await websocket.receive_text()
                msg = json.loads(data)
                cmd = msg.get("command")

                if cmd == "reset":
                    tools = DemoTools()
                    agent = Agent(tools, strict_finish=True)
                    agent.start("demo-stream")
                    await websocket.send_json({
                        "event": "reset",
                        "status": "ready"
                    })

                elif cmd == "observe":
                    word = msg.get("word", "")
                    out = agent.observe(word) or {}
                    filters = out.get("filters", {})
                    n_hat = agent.estimator.estimate(filters)

                    commit_id = out.get("commit")
                    product_details = CATALOGUE_BY_ID.get(commit_id) if commit_id else None

                    await websocket.send_json({
                        "event": "observe",
                        "word": word,
                        "words_so_far": agent.words,
                        "filters": filters,
                        "confidence": out.get("confidence", 0.0),
                        "commit": commit_id,
                        "product": product_details,
                        "n_hat": round(n_hat, 2),
                        "searches": tools.searches,
                        "in_corr": bool(getattr(agent, "last_signals", {}).get("in_corr", False) or getattr(agent, "corr_unresolved", False)),
                        "ready_at": agent.ready_at,
                    })

                elif cmd == "finish":
                    final_pid = agent.finish()
                    filters = dict(agent.prev_filters)
                    product_details = CATALOGUE_BY_ID.get(final_pid) if final_pid else None

                    await websocket.send_json({
                        "event": "finish",
                        "final_pid": final_pid,
                        "product": product_details,
                        "total_searches": tools.searches,
                        "filters": filters,
                    })

        except WebSocketDisconnect:
            pass

    if __name__ == "__main__":
        print("Starting Anticipatory Commerce AgentX Live Demo on http://localhost:8000")
        uvicorn.run(app, host="127.0.0.1", port=8000)

except ImportError:
    print("FastAPI not available; use standard HTTP server.")
