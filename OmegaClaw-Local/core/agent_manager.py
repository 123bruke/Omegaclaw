"""
Agent Manager
Registers agents, assigns tasks, tracks execution, and collects outputs.
"""

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AgentManager:
    """
    Registry and dispatcher for all specialized agents.
    Agents are registered with a name and a callable that accepts keyword args.
    """

    def __init__(self):
        self._registry: dict[str, Any] = {}
        logger.info("AgentManager initialized")

    def register(self, name: str, agent: Any) -> None:
        """Register an agent instance under a given name."""
        self._registry[name] = agent
        logger.info(f"AgentManager: registered agent '{name}'")

    def get(self, name: str) -> Any:
        """Retrieve a registered agent by name."""
        if name not in self._registry:
            raise KeyError(f"Agent '{name}' not registered")
        return self._registry[name]

    def list_agents(self) -> list[str]:
        return list(self._registry.keys())

    def execute_task(self, agent_name: str, method: str, **kwargs) -> Any:
        """
        Execute a named method on a registered agent with provided kwargs.

        Args:
            agent_name: Registered agent name
            method: Method name to call on the agent
            **kwargs: Arguments forwarded to the method

        Returns:
            Output from the agent method
        """
        agent = self.get(agent_name)
        fn: Callable = getattr(agent, method, None)
        if fn is None:
            raise AttributeError(f"Agent '{agent_name}' has no method '{method}'")

        logger.info(f"AgentManager: executing {agent_name}.{method}()")
        try:
            result = fn(**kwargs)
            logger.info(f"AgentManager: {agent_name}.{method}() completed")
            return result
        except Exception as e:
            logger.error(f"AgentManager: {agent_name}.{method}() failed: {e}")
            raise
