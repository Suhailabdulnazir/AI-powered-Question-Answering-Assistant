from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logging_config import setup_logging, get_logger
from app.routers import documents,chat

setup_logging()
logger = get_logger(__name__)

app = FastAPI(title="RAG QA Assistant", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for local dev / a demo; restrict in real production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.on_event("startup")
def on_startup():
    logger.info("RAG QA Assistant starting up | llm_provider=%s", settings.llm_provider)


@app.get("/")
def root():
    return {
        "message": "RAG QA Assistant API is running.",
        "docs": "/docs",
        "health": "/health",
    }
@app.get("/health")
def health_check():
    active_key_loaded = (
        bool(settings.groq_api_key)
        if settings.llm_provider == "groq"
        else bool(settings.anthropic_api_key)
    )
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_key_loaded": active_key_loaded,
    }

     
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"error": "An unexpected error occurred. Please try again."},
    )