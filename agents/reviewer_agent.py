"""
Reviewer Agent
Checks quality, improves clarity, detects errors, and refines responses.
"""

import logging
from llm.ollama_client import OllamaClient
from llm.prompt_templates import REVIEWER_SYSTEM, REVIEWER_PROMPT
from core.config import config

logger = logging.getLogger(__name__)


class ReviewerAgent:
    """Critically reviews and improves draft responses."""

    def __init__(self):
        self.model = config.REVIEWER_MODEL
        logger.info("ReviewerAgent initialized")

    def review(self, task: str, draft: str, query: str) -> str:
        """
        Review and improve a draft response.

        Args:
            task: Review task from supervisor plan
            draft: Draft response from writer agent
            query: Original user query

        Returns:
            Improved final response string
        """
        logger.info(f"[Reviewer] Starting review of draft ({len(draft)} chars)...")

        full_prompt = f"{REVIEWER_SYSTEM}\n\n{REVIEWER_PROMPT.format(task=task, draft=draft, query=query)}"

        try:
            result = OllamaClient.invoke(self.model, full_prompt, temperature=0.3)
            logger.info(f"[Reviewer] Review complete. Output length: {len(result)}")
            return result
        except Exception as e:
            logger.error(f"[Reviewer] Error: {e}. Returning original draft.")
            return draft
