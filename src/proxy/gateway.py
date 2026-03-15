"""
VS Code Copilot Integration Gateway — with Swarm Debug Console
Reads COPILOT_GITHUB_TOKEN from .env and proxies OpenAI-compatible requests.
Also hosts the real-time Debug Console at GET /debug.
"""
import os
import sys
import json
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

# Ensure project root is on sys.path so src.* imports work regardless of cwd
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from src.debug.event_bus import publish, subscribe, unsubscribe

load_dotenv()

COPILOT_TOKEN = os.getenv("COPILOT_GITHUB_TOKEN")
GITHUB_COPILOT_API_URL = "https://api.githubcopilot.com"
GITHUB_TOKEN_EXCHANGE_URL = "https://api.github.com/copilot_internal/v2/token"

# ---------------------------------------------------------------------------
# HTTP client + token cache
# ---------------------------------------------------------------------------
_http_client: httpx.AsyncClient | None = None
_cached_copilot_token: str | None = None

# ---------------------------------------------------------------------------
# In-memory state store for debug console
# thread_id -> latest graph state snapshot
# ---------------------------------------------------------------------------
_session_store: dict[str, dict] = {}
# thread_id -> asyncio.Event signalling a human resume is approved
_resume_events: dict[str, asyncio.Event] = {}
_clarification_store: dict[str, str] = {}  # thread_id -> clarification text


async def get_copilot_session_token(pat: str) -> str:
    """Exchanges a GitHub PAT for a transient Copilot session token (with cache)."""
    global _cached_copilot_token
    if _cached_copilot_token:
        return _cached_copilot_token
    resp = await _http_client.get(
        GITHUB_TOKEN_EXCHANGE_URL,
        headers={"Authorization": f"Bearer {pat}", "Accept": "application/json"},
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code,
                            detail=f"Failed to exchange token: {resp.text}")
    _cached_copilot_token = resp.json().get("token")
    return _cached_copilot_token


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(timeout=60.0)
    yield
    await _http_client.aclose()


app = FastAPI(title="MAD Swarm Gateway + Debug Console", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Serve static debug UI files
# ---------------------------------------------------------------------------
UI_DIR = Path(__file__).parent / "ui"
UI_DIR.mkdir(exist_ok=True)
app.mount("/debug/static", StaticFiles(directory=str(UI_DIR)), name="debug_static")


# ---------------------------------------------------------------------------
# Copilot Proxy
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    if not COPILOT_TOKEN:
        raise HTTPException(status_code=500, detail="COPILOT_GITHUB_TOKEN missing from .env")

    token_to_use = COPILOT_TOKEN
    client_body = await request.json()

    headers = {
        "Authorization": f"Bearer {token_to_use}",
        "Editor-Version": "vscode/1.90.0",
        "Editor-Plugin-Version": "copilot-chat/0.15.0",
        "User-Agent": "GithubCopilot/1.155.0",
        "Content-Type": "application/json",
        **{k: v for k, v in request.headers.items() if k.lower().startswith("copilot-")},
    }

    upstream_req = _http_client.build_request(
        "POST", f"{GITHUB_COPILOT_API_URL}/chat/completions",
        json=client_body, headers=headers,
    )
    upstream_resp = await _http_client.send(upstream_req, stream=True)

    # The user requested NO token exchange fallback. We hit the API directly with the available token.
    # If it fails, we simply pass through the failure to the client.

    # Log to debug bus
    publish("llm_request", {
        "model": client_body.get("model"),
        "message_count": len(client_body.get("messages", [])),
        "status": upstream_resp.status_code,
    })

    return StreamingResponse(
        upstream_resp.aiter_raw(),
        status_code=upstream_resp.status_code,
        media_type=upstream_resp.headers.get("content-type", "application/json"),
    )


# ---------------------------------------------------------------------------
# Debug Console — REST endpoints
# ---------------------------------------------------------------------------

@app.get("/debug", response_class=HTMLResponse)
async def serve_debug_ui():
    """Serves the main Debug Console HTML page."""
    html_path = UI_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Debug UI not found. Run build step.</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/debug/sessions")
async def list_sessions():
    """Returns all known thread_ids and their latest state summary."""
    return {
        tid: {
            "macro_phase": state.get("macro_phase"),
            "active_agent": state.get("active_agent"),
            "artifact_keys": list((state.get("artifacts") or {}).keys()),
            "message_count": len(state.get("messages") or []),
            "interrupted": state.get("interrupted", False),
        }
        for tid, state in _session_store.items()
    }


@app.get("/debug/state/{thread_id}")
async def get_session_state(thread_id: str):
    """Returns full state for a specific session thread."""
    if thread_id not in _session_store:
        raise HTTPException(status_code=404, detail=f"Session '{thread_id}' not found")
    state = _session_store[thread_id]

    # Serialize messages for JSON
    messages = []
    for m in (state.get("messages") or []):
        content = m.content if hasattr(m, "content") else str(m)
        tool_calls = []
        if hasattr(m, "tool_calls") and m.tool_calls:
            tool_calls = [{"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
        messages.append({
            "role": getattr(m, "type", "unknown"),
            "content": content,
            "tool_calls": tool_calls,
        })

    return {
        "thread_id": thread_id,
        "macro_phase": state.get("macro_phase"),
        "active_agent": state.get("active_agent"),
        "interrupted": state.get("interrupted", False),
        "clarification_requested": state.get("clarification_requested"),
        "artifacts": state.get("artifacts") or {},
        "messages": messages,
    }


@app.post("/debug/resume/{thread_id}")
async def resume_session(thread_id: str):
    """Signal the graph to resume after a human interrupt."""
    event = _resume_events.get(thread_id)
    if event:
        event.set()
        publish("resumed", {"thread_id": thread_id, "action": "approved"})
        return {"status": "resumed", "thread_id": thread_id}
    raise HTTPException(status_code=404, detail=f"No pending interrupt for '{thread_id}'")


@app.post("/debug/clarify/{thread_id}")
async def submit_clarification(thread_id: str, request: Request):
    """Inject a clarification response into the session."""
    body = await request.json()
    clarification = body.get("clarification", "")
    _clarification_store[thread_id] = clarification
    event = _resume_events.get(thread_id)
    if event:
        event.set()
    publish("clarification_submitted", {"thread_id": thread_id, "clarification": clarification})
    return {"status": "clarification_stored", "thread_id": thread_id}


@app.get("/debug/artifact/{thread_id}/{artifact_name}")
async def get_artifact(thread_id: str, artifact_name: str):
    """Returns the raw content of a specific artifact."""
    state = _session_store.get(thread_id, {})
    artifacts = state.get("artifacts") or {}
    if artifact_name not in artifacts:
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact_name}' not found")
    return {"artifact_name": artifact_name, "content": artifacts[artifact_name]}


# ---------------------------------------------------------------------------
# Debug Console — WebSocket for real-time events
# ---------------------------------------------------------------------------

@app.websocket("/debug/ws")
async def debug_websocket(websocket: WebSocket):
    """WebSocket endpoint — streams all swarm events to the browser."""
    await websocket.accept()
    q = await subscribe()
    try:
        while True:
            try:
                # Wait for an event with a short timeout so we can detect disconnects
                msg = await asyncio.wait_for(q.get(), timeout=30.0)
                await websocket.send_text(msg)
            except asyncio.TimeoutError:
                # Send heartbeat ping to keep connection alive
                await websocket.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        pass
    finally:
        unsubscribe(q)


# ---------------------------------------------------------------------------
# Public helpers for graph nodes to update debug state
# ---------------------------------------------------------------------------

def update_session_state(thread_id: str, state: dict) -> None:
    """Called from graph callbacks to update the debug state store."""
    _session_store[thread_id] = state


def register_interrupt(thread_id: str) -> asyncio.Event:
    """Register a resume event for a thread awaiting human input."""
    event = asyncio.Event()
    _resume_events[thread_id] = event
    return event


def get_pending_clarification(thread_id: str) -> Optional[str]:
    """Retrieve and clear a submitted clarification response."""
    return _clarification_store.pop(thread_id, None)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
