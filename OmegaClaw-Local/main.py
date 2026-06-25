"""
OmegaClaw Local Multi-Agent System
Main entry point — starts FastAPI server with all routes mounted.
"""

import logging
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import config

# ─── Logging Setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.LOG_FILE),
    ],
)
logger = logging.getLogger("omegaclaw")


# ─── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  OmegaClaw Local Multi-Agent System — Starting Up")
    logger.info(f"  Ollama URL : {config.OLLAMA_BASE_URL}")
    logger.info(f"  Supervisor : {config.SUPERVISOR_MODEL}")
    logger.info(f"  Research   : {config.RESEARCH_MODEL}")
    logger.info(f"  Writer     : {config.WRITER_MODEL}")
    logger.info(f"  Reviewer   : {config.REVIEWER_MODEL}")
    logger.info(f"  Memory     : {config.MEMORY_MODEL}")
    logger.info("=" * 60)
    yield
    logger.info("OmegaClaw shutting down.")


# ─── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="OmegaClaw Local Multi-Agent System",
    description=(
        "A fully local AI agent platform built with LangGraph, LangChain, and Ollama. "
        "Runs a Supervisor → Research → Writer → Reviewer → Memory pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, tags=["OmegaClaw"])


# ─── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=config.API_RELOAD,
        log_level=config.LOG_LEVEL.lower(),
    )
