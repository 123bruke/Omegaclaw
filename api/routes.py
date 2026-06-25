"""
FastAPI Routes
Defines /chat, /memory, and /health endpoints.
"""

import logging
from fastapi import APIRouter, HTTPException
from api.schemas import (
    ChatRequest, ChatResponse, AgentOutput,
    MemoryQueryRequest, MemoryQueryResponse, MemoryDocument,
    HealthResponse,
)
from core.workflow import OmegaClawWorkflow
from memory.vector_store import vector_store
from memory.conversation_memory import conversation_memory
from core.config import config

logger = logging.getLogger(__name__)

router = APIRouter()

# Singleton workflow (shared across requests)
_workflow: OmegaClawWorkflow | None = None


def get_workflow() -> OmegaClawWorkflow:
    global _workflow
    if _workflow is None:
        logger.info("Initializing OmegaClawWorkflow...")
        _workflow = OmegaClawWorkflow()
    return _workflow


@router.post("/chat", response_model=ChatResponse, summary="Run multi-agent pipeline")
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Submit a query to the OmegaClaw multi-agent system.
    Runs: Supervisor → Research → Writer → Reviewer → Memory
    """
    logger.info(f"POST /chat | session={request.session_id} | query={request.query[:60]}...")
    try:
        workflow = get_workflow()
        state = workflow.run(query=request.query, session_id=request.session_id)

        return ChatResponse(
            session_id=request.session_id,
            query=request.query,
            final_response=state.get("final_response", ""),
            agent_outputs=AgentOutput(
                intent=state.get("intent", ""),
                research=state.get("research_output", ""),
                draft=state.get("writer_output", ""),
                reviewed=state.get("reviewer_output", ""),
                memory_summary=state.get("memory_summary", ""),
            ),
            error=state.get("error"),
        )
    except Exception as e:
        logger.error(f"POST /chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/memory", response_model=MemoryQueryResponse, summary="Query vector memory")
async def query_memory(request: MemoryQueryRequest) -> MemoryQueryResponse:
    """
    Retrieve semantically relevant documents from long-term vector memory.
    """
    logger.info(f"POST /memory | query={request.query[:60]}")
    try:
        docs = vector_store.retrieve(request.query, top_k=request.top_k)
        return MemoryQueryResponse(
            query=request.query,
            results=[
                MemoryDocument(
                    id=d["id"],
                    content=d["content"],
                    metadata=d["metadata"],
                )
                for d in docs
            ],
            total_stored=vector_store.count(),
        )
    except Exception as e:
        logger.error(f"POST /memory error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health() -> HealthResponse:
    """
    Returns current system status including Ollama URL, vector store size,
    and number of active conversation sessions.
    """
    return HealthResponse(
        status="ok",
        ollama_url=config.OLLAMA_BASE_URL,
        vector_store_count=vector_store.count(),
        active_sessions=conversation_memory.session_count(),
    )
