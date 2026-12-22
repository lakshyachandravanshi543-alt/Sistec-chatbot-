import asyncio
from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.guardrails import validate_query
from backend.rag import close_qdrant, stream_rag_answer
from backend.updater import (
    get_update_status,
    is_auto_update_enabled,
    is_safe_sistec_url,
    is_update_running,
    rollback_last_update,
    run_update,
    scheduler_loop,
)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / "backend" / ".env")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage application startup, background auto-updater, and clean Qdrant shutdown."""
    updater_task: asyncio.Task | None = None
    if is_auto_update_enabled():
        updater_task = asyncio.create_task(scheduler_loop())
    try:
        yield
    finally:
        if updater_task is not None:
            updater_task.cancel()
            try:
                await updater_task
            except asyncio.CancelledError:
                pass
        close_qdrant()


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="SISTec-GN Official AI Chatbot API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    history: list[HistoryMessage] = []


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/chat")
@limiter.limit("20/minute")
def chat_endpoint(request: Request, payload: ChatRequest) -> StreamingResponse:
    """Validate user query and stream a grounded RAG response."""
    is_safe, result = validate_query(payload.query)
    if not is_safe:
        raise HTTPException(status_code=400, detail=result)

    safe_history = [
        {"role": m.role, "content": m.content[:400]}
        for m in (payload.history or [])[-6:]
        if m.role in ("user", "assistant") and m.content.strip()
    ]

    return StreamingResponse(
        stream_rag_answer(result, history=safe_history),
        media_type="text/plain; charset=utf-8",
    )


class AdminUpdateRequest(BaseModel):
    tier: Literal["all", "fast", "medium", "slow"] = "all"
    url: str | None = None


def verify_admin_key(x_admin_key: str | None = Header(default=None, alias="X-Admin-Key")) -> None:
    """Validate X-Admin-Key header using constant-time comparison; fail closed if unconfigured."""
    expected_key = os.getenv("ADMIN_API_KEY", "")
    if not expected_key:
        raise HTTPException(status_code=503, detail="Admin API is disabled.")
    if not x_admin_key or not hmac.compare_digest(x_admin_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key.")


@app.post("/admin/update", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_admin_key)])
async def admin_trigger_update(payload: AdminUpdateRequest | None = None) -> JSONResponse:
    """Trigger a background website update for a tier or single validated URL."""
    req = payload or AdminUpdateRequest()
    if req.url and not is_safe_sistec_url(req.url):
        raise HTTPException(status_code=400, detail="URL rejected by sistecgn.ac.in domain lock.")
    if is_update_running():
        raise HTTPException(status_code=409, detail="An update job is already in progress.")

    asyncio.create_task(asyncio.to_thread(run_update, req.tier, req.url, False))
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "status": "accepted",
            "tier": req.tier,
            "url": req.url,
        },
    )


@app.get("/admin/update-status", dependencies=[Depends(verify_admin_key)])
def admin_update_status() -> dict:
    """Return updater status, schedules, tracked URL count, and recent changelog."""
    return get_update_status()


@app.post("/admin/rollback", dependencies=[Depends(verify_admin_key)])
async def admin_rollback() -> dict:
    """Rollback the latest update snapshot into scraped_pages.json and Qdrant."""
    if is_update_running():
        raise HTTPException(status_code=409, detail="Cannot rollback while an update is running.")
    result = await asyncio.to_thread(rollback_last_update)
    if result.get("status") == "conflict":
        raise HTTPException(status_code=409, detail=result.get("message", "Conflict"))
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=result.get("message", "No backup found"))
    return result


FALLBACK_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SISTec-GN Assistant</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; height: 100vh; }
    header { padding: 14px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; align-items: center; justify-content: space-between; }
    .title-wrap { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; }
    .dot-live { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; }
    #clearBtn { padding: 6px 12px; font-size: 12px; background: #0f172a; color: #cbd5e1; border: 1px solid #334155; border-radius: 6px; cursor: pointer; font-weight: 500; }
    #clearBtn:hover { background: #334155; color: #fff; }
    #chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 78%; padding: 10px 14px; border-radius: 14px; line-height: 1.55; word-break: break-word; font-size: 14.5px; }
    .user { align-self: flex-end; background: #2563eb; border-bottom-right-radius: 4px; }
    .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; border-bottom-left-radius: 4px; }
    .err { align-self: flex-start; background: #7f1d1d; }
    .typing { display: inline-flex; gap: 4px; align-items: center; padding: 4px 2px; }
    .typing span { width: 6px; height: 6px; border-radius: 50%; background: #94a3b8; animation: pulse 1.2s infinite ease-in-out; }
    .typing span:nth-child(2) { animation-delay: 0.2s; }
    .typing span:nth-child(3) { animation-delay: 0.4s; }
    @keyframes pulse { 0%, 80%, 100% { opacity: 0.3; transform: scale(0.85); } 40% { opacity: 1; transform: scale(1.1); } }
    .links-bar { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }
    .links-bar a { font-size: 12px; color: #93c5fd; background: #0f172a; padding: 4px 9px; border-radius: 6px; text-decoration: none; border: 1px solid #334155; }
    .links-bar a:hover { border-color: #60a5fa; color: #bfdbfe; }
    form { display: flex; gap: 8px; padding: 12px 16px; background: #1e293b; border-top: 1px solid #334155; }
    input { flex: 1; padding: 11px 14px; border-radius: 10px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14.5px; outline: none; }
    input:focus { border-color: #3b82f6; }
    #send { padding: 10px 20px; border: none; border-radius: 10px; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
    #send:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div class="title-wrap"><span class="dot-live"></span>SISTec-GN Assistant</div>
    <button id="clearBtn" type="button">New chat</button>
  </header>
  <div id="chat">
    <div class="msg bot">Hey! How can I help you today?</div>
  </div>
  <form id="form">
    <input id="input" type="text" placeholder="Ask anything about SISTec-GN..." autocomplete="off" />
    <button id="send" type="submit">Send</button>
  </form>
  <script>
    const chat = document.getElementById("chat");
    const form = document.getElementById("form");
    const input = document.getElementById("input");
    const sendBtn = document.getElementById("send");
    const clearBtn = document.getElementById("clearBtn");
    let chatHistory = [];

    function addMsg(cls) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
      return div;
    }

    function showTyping(el) {
      el.textContent = "";
      const wrap = document.createElement("div");
      wrap.className = "typing";
      for (let i = 0; i < 3; i++) wrap.appendChild(document.createElement("span"));
      el.appendChild(wrap);
    }

    function renderFormatted(el, rawText) {
      el.textContent = "";
      const lines = rawText.split("\n");
      lines.forEach((line, idx) => {
        if (idx > 0) el.appendChild(document.createElement("br"));
        const parts = line.split(/(\*\*[^*]+\*\*)/g);
        for (const part of parts) {
          if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
            const strong = document.createElement("strong");
            strong.textContent = part.slice(2, -2);
            el.appendChild(strong);
          } else {
            el.appendChild(document.createTextNode(part));
          }
        }
      });
    }

    function appendLinks(el, links) {
      if (!Array.isArray(links) || !links.length) return;
      const bar = document.createElement("div");
      bar.className = "links-bar";
      for (const l of links) {
        if (!l || !l.url) continue;
        const a = document.createElement("a");
        a.href = l.url;
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = l.title || l.url;
        bar.appendChild(a);
      }
      el.appendChild(bar);
    }

    clearBtn.addEventListener("click", () => {
      chatHistory = [];
      chat.textContent = "";
      const greet = addMsg("bot");
      greet.textContent = "Hey! How can I help you today?";
      input.focus();
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = input.value.trim();
      if (!query) return;
      input.value = "";
      const userDiv = addMsg("user");
      userDiv.textContent = query;
      const botDiv = addMsg("bot");
      showTyping(botDiv);
      sendBtn.disabled = true;

      const historyToSend = chatHistory.slice(-6);
      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, history: historyToSend }),
        });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          botDiv.className = "msg err";
          botDiv.textContent = errData.detail || ("HTTP " + res.status);
          return;
        }
        let fullText = "";
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          fullText += decoder.decode(value, { stream: true });
          const idx = fullText.indexOf("__LINKS__:");
          const visible = idx >= 0 ? fullText.slice(0, idx).trimEnd() : fullText;
          renderFormatted(botDiv, visible);
          chat.scrollTop = chat.scrollHeight;
        }
        fullText += decoder.decode();
        const splitIdx = fullText.indexOf("__LINKS__:");
        const answerOnly = splitIdx >= 0 ? fullText.slice(0, splitIdx).trimEnd() : fullText.trimEnd();
        renderFormatted(botDiv, answerOnly);
        if (splitIdx >= 0) {
          try {
            const links = JSON.parse(fullText.slice(splitIdx + 10).trim());
            appendLinks(botDiv, links);
          } catch {}
        }
        if (answerOnly && !answerOnly.startsWith("[BACKEND ERROR]")) {
          chatHistory.push({ role: "user", content: query });
          chatHistory.push({ role: "assistant", content: answerOnly.slice(0, 400) });
          if (chatHistory.length > 12) chatHistory = chatHistory.slice(-12);
        }
      } catch (err) {
        botDiv.className = "msg err";
        botDiv.textContent = "Request failed: " + err.message;
      } finally {
        sendBtn.disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>
"""

SKIP_DIRS = {".git", "node_modules", "data", "__pycache__", ".venv", "venv", "env", "backend"}


def _find_static_index() -> Path | None:
    for path in BASE_DIR.rglob("index.html"):
        rel_parts = set(path.relative_to(BASE_DIR).parts[:-1])
        if rel_parts & SKIP_DIRS:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        if "/src/main." in content:
            continue
        return path
    return None


index_file = _find_static_index()
if index_file is not None:
    print(f"[UI] Serving {index_file}")
    if index_file.parent == BASE_DIR:
        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(index_file)
    else:
        app.mount("/", StaticFiles(directory=index_file.parent, html=True), name="frontend")
else:
    print("[UI] No built index.html found -> serving built-in chat UI at http://127.0.0.1:8000")

    @app.get("/", response_class=HTMLResponse)
    def serve_builtin_ui() -> HTMLResponse:
        return HTMLResponse(FALLBACK_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)