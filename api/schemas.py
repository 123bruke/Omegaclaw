"""
API Schemas
Pydantic models for FastAPI request/response validation.
"""

from typing import Optional, Any
from pydantic import BaseModel, Field
import uuid


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User query")
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Session identifier for conversation continuity",
    )


class AgentOutput(BaseModel):
    intent: str
    research: str
    draft: str
    reviewed: str
    memory_summary: str


class ChatResponse(BaseModel):
    session_id: str
    query: str
    final_response: str
    agent_outputs: AgentOutput
    error: Optional[str] = None


class MemoryQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class MemoryDocument(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any]


class MemoryQueryResponse(BaseModel):
    query: str
    results: list[MemoryDocument]
    total_stored: int


class HealthResponse(BaseModel):
    status: str
    ollama_url: str
    vector_store_count: int
    active_sessions: int
