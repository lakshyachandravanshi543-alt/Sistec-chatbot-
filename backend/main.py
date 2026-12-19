from contextlib import asynccontextmanager
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.guardrails import validate_query
from backend.rag import close_qdrant, stream_rag_answer

load_dotenv(os.path.join("backend", ".env"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage application startup and clean Qdrant shutdown."""
    try:
        yield
    finally:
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


class ChatRequest(BaseModel):
    query: str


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

    return StreamingResponse(
        stream_rag_answer(result),
        media_type="text/plain; charset=utf-8",
    )
