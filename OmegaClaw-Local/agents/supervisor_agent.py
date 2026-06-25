"""
Supervisor Agent
Receives user query, analyzes intent, decomposes into subtasks, creates execution plan.
"""

import json
import logging
import re
from typing import Any

from llm.ollama_client import OllamaClient
from llm.prompt_templates import SUPERVISOR_SYSTEM, SUPERVISOR_PROMPT
from core.config import config

logger = logging.getLogger(__name__)

DEFAULT_PLAN = {
    "intent": "Answer user query",
    "subtasks": [
        {"agent": "research", "task": "Research the topic thoroughly"},
        {"agent": "writer",   "task": "Write a clear, structured response"},
        {"agent": "reviewer", "task": "Review and improve the response"},
        {"agent": "memory",   "task": "Store this interaction for future reference"},
    ],
}


class SupervisorAgent:
    """Decomposes user queries into structured execution plans."""

    def __init__(self):
        self.model = config.SUPERVISOR_MODEL
        logger.info("SupervisorAgent initialized")

    def analyze(self, query: str, context: str = "") -> dict[str, Any]:
        """
        Analyze query and return a structured execution plan.
        Falls back to a default plan if LLM output cannot be parsed.
        """
        logger.info(f"[Supervisor] Analyzing query: {query[:80]}...")
        prompt = SUPERVISOR_PROMPT.format(query=query, context=context or "None")
        full_prompt = f"{SUPERVISOR_SYSTEM}\n\n{prompt}"

        try:
            raw = OllamaClient.invoke(self.model, full_prompt, temperature=0.3)
            plan = self._parse_plan(raw)
            logger.info(f"[Supervisor] Plan created with {len(plan['subtasks'])} subtasks")
            return plan
        except Exception as e:
            logger.error(f"[Supervisor] Error: {e}. Using default plan.")
            return DEFAULT_PLAN

    def _parse_plan(self, raw: str) -> dict[str, Any]:
        """Extract and validate JSON execution plan from LLM response."""
        # Try to extract JSON block if wrapped in markdown
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            raw = json_match.group(0)

        plan = json.loads(raw)

        # Validate required keys
        if "intent" not in plan or "subtasks" not in plan:
            raise ValueError("Plan missing required keys")
        if not isinstance(plan["subtasks"], list) or len(plan["subtasks"]) == 0:
            raise ValueError("Subtasks must be a non-empty list")

        return plan
