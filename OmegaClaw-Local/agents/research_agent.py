"""
Research Agent
Gathers information, analyzes context, and generates factual content.
"""

import logging
from llm.ollama_client import OllamaClient
from llm.prompt_templates import RESEARCH_SYSTEM, RESEARCH_PROMPT
from core.config import config

logger = logging.getLogger(__name__)


class ResearchAgent:
    """Produces comprehensive research findings for a given task."""

    def __init__(self):
        self.model = config.RESEARCH_MODEL
        logger.info("ResearchAgent initialized")

    def research(self, task: str, query: str, memory_context: str = "") -> str:
        """
        Execute research task and return detailed findings.

        Args:
            task: Specific research task from supervisor plan
            query: Original user query
            memory_context: Relevant past interactions from memory

        Returns:
            String with research findings
        """
        logger.info(f"[Research] Starting task: {task[:80]}...")

        context_section = ""
        if memory_context:
            context_section = f"\n\nRelevant past context:\n{memory_context}"

        prompt_text = RESEARCH_PROMPT.format(task=task, query=query) + context_section
        full_prompt = f"{RESEARCH_SYSTEM}\n\n{prompt_text}"

        try:
            result = OllamaClient.invoke(self.model, full_prompt, temperature=0.6)
            logger.info(f"[Research] Completed. Output length: {len(result)}")
            return result
        except Exception as e:
            logger.error(f"[Research] Error: {e}")
            return f"Research could not be completed due to an error: {e}"
