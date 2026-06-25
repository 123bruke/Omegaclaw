"""
OmegaClaw LangGraph Workflow
Defines the stateful multi-agent pipeline using LangGraph.

Graph:
  START → supervisor → research → writer → reviewer → memory → END
"""

import logging
from typing import TypedDict, Optional, Any
from langgraph.graph import StateGraph, END

from agents.supervisor_agent import SupervisorAgent
from agents.research_agent import ResearchAgent
from agents.writer_agent import WriterAgent
from agents.reviewer_agent import ReviewerAgent
from agents.memory_agent import MemoryAgent

logger = logging.getLogger(__name__)

# Module-level agent registry — set by OmegaClawWorkflow before graph execution
_AGENTS: dict[str, Any] = {}


# ─── State Schema ──────────────────────────────────────────────────────────────

class OmegaClawState(TypedDict):
    # Input
    query: str
    session_id: str

    # Supervisor outputs
    intent: str
    plan: list[dict]

    # Agent outputs
    research_output: str
    writer_output: str
    reviewer_output: str
    memory_summary: str

    # Memory context (injected before research)
    memory_context: str

    # Final
    final_response: str
    error: Optional[str]


# ─── Node Functions ────────────────────────────────────────────────────────────

def supervisor_node(state: OmegaClawState) -> dict:
    logger.info("[Workflow] Supervisor node executing")
    supervisor: SupervisorAgent = _AGENTS["supervisor"]
    memory: MemoryAgent = _AGENTS["memory"]

    context_data = memory.retrieve_context(state["query"], state["session_id"])
    combined_context = context_data["conversation"] + "\n" + context_data["semantic"]

    plan = supervisor.analyze(state["query"], context=combined_context)
    return {
        "intent": plan.get("intent", ""),
        "plan": plan.get("subtasks", []),
        "memory_context": combined_context,
    }


def research_node(state: OmegaClawState) -> dict:
    logger.info("[Workflow] Research node executing")
    research: ResearchAgent = _AGENTS["research"]

    task = _find_task(state["plan"], "research")
    result = research.research(
        task=task,
        query=state["query"],
        memory_context=state.get("memory_context", ""),
    )
    return {"research_output": result}


def writer_node(state: OmegaClawState) -> dict:
    logger.info("[Workflow] Writer node executing")
    writer: WriterAgent = _AGENTS["writer"]

    task = _find_task(state["plan"], "writer")
    result = writer.write(
        task=task,
        research=state["research_output"],
        query=state["query"],
    )
    return {"writer_output": result}


def reviewer_node(state: OmegaClawState) -> dict:
    logger.info("[Workflow] Reviewer node executing")
    reviewer: ReviewerAgent = _AGENTS["reviewer"]

    task = _find_task(state["plan"], "reviewer")
    result = reviewer.review(
        task=task,
        draft=state["writer_output"],
        query=state["query"],
    )
    return {"reviewer_output": result, "final_response": result}


def memory_node(state: OmegaClawState) -> dict:
    logger.info("[Workflow] Memory node executing")
    memory: MemoryAgent = _AGENTS["memory"]

    task = _find_task(state["plan"], "memory")
    summary = memory.store_interaction(
        task=task,
        query=state["query"],
        final_response=state["final_response"],
        session_id=state["session_id"],
    )
    return {"memory_summary": summary}


# ─── Helper ────────────────────────────────────────────────────────────────────

def _find_task(plan: list[dict], agent_name: str) -> str:
    for step in plan:
        if step.get("agent") == agent_name:
            return step.get("task", f"Handle {agent_name} task")
    return f"Handle {agent_name} task"


# ─── Graph Builder ─────────────────────────────────────────────────────────────

class OmegaClawWorkflow:
    """Builds and runs the LangGraph multi-agent pipeline."""

    def __init__(self):
        self.supervisor = SupervisorAgent()
        self.research = ResearchAgent()
        self.writer = WriterAgent()
        self.reviewer = ReviewerAgent()
        self.memory = MemoryAgent()

        self._graph = self._build_graph()
        logger.info("OmegaClawWorkflow initialized")

    def _build_graph(self):
        builder = StateGraph(OmegaClawState)

        builder.add_node("supervisor", supervisor_node)
        builder.add_node("research", research_node)
        builder.add_node("writer", writer_node)
        builder.add_node("reviewer", reviewer_node)
        builder.add_node("memory", memory_node)

        builder.set_entry_point("supervisor")
        builder.add_edge("supervisor", "research")
        builder.add_edge("research", "writer")
        builder.add_edge("writer", "reviewer")
        builder.add_edge("reviewer", "memory")
        builder.add_edge("memory", END)

        return builder.compile()

    def run(self, query: str, session_id: str = "default") -> dict[str, Any]:
        """
        Execute the full multi-agent pipeline for a user query.

        Returns:
            Final state dict with all agent outputs.
        """
        logger.info(f"[Workflow] Starting pipeline for session={session_id}")

        # Register agents in the module-level registry before graph execution
        global _AGENTS
        _AGENTS = {
            "supervisor": self.supervisor,
            "research":   self.research,
            "writer":     self.writer,
            "reviewer":   self.reviewer,
            "memory":     self.memory,
        }

        initial_state: OmegaClawState = {
            "query": query,
            "session_id": session_id,
            "intent": "",
            "plan": [],
            "research_output": "",
            "writer_output": "",
            "reviewer_output": "",
            "memory_summary": "",
            "memory_context": "",
            "final_response": "",
            "error": None,
        }

        try:
            final_state = self._graph.invoke(initial_state)
            logger.info("[Workflow] Pipeline complete")
            return dict(final_state)
        except Exception as e:
            logger.error(f"[Workflow] Pipeline error: {e}")
            return {**initial_state, "error": str(e), "final_response": f"System error: {e}"}
