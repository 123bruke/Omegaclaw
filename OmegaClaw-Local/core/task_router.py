"""
Task Router
Maps agent names from the supervisor plan to AgentManager dispatch calls.
"""

import logging
from typing import Any
from core.agent_manager import AgentManager

logger = logging.getLogger(__name__)

# Maps agent name → (method_name, required_kwargs_keys)
AGENT_DISPATCH_MAP = {
    "research": ("research", ["task", "query"]),
    "writer":   ("write",    ["task", "research", "query"]),
    "reviewer": ("review",   ["task", "draft", "query"]),
    "memory":   ("store_interaction", ["task", "query", "final_response", "session_id"]),
}


class TaskRouter:
    """Routes subtasks from the supervisor plan to the correct agent methods."""

    def __init__(self, manager: AgentManager):
        self.manager = manager

    def route(self, agent_name: str, **kwargs) -> Any:
        """
        Route a task to the appropriate agent method.

        Args:
            agent_name: Agent identifier ('research', 'writer', etc.)
            **kwargs: All context variables available for routing

        Returns:
            Agent output
        """
        if agent_name not in AGENT_DISPATCH_MAP:
            logger.warning(f"TaskRouter: unknown agent '{agent_name}', skipping")
            return None

        method, required_keys = AGENT_DISPATCH_MAP[agent_name]

        # Build kwargs restricted to what this agent method needs
        call_kwargs = {k: kwargs[k] for k in required_keys if k in kwargs}

        logger.info(f"TaskRouter: routing to {agent_name}.{method}()")
        return self.manager.execute_task(agent_name, method, **call_kwargs)
