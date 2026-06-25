"""
Writer Agent
Converts research findings into a structured, professional response.
"""

import logging
from llm.ollama_client import OllamaClient
from llm.prompt_templates import WRITER_SYSTEM, WRITER_PROMPT
from core.config import config

logger = logging.getLogger(__name__)


class WriterAgent:
    """Produces polished, structured responses from research findings."""

    def __init__(self):
        self.model = config.WRITER_MODEL
        logger.info("WriterAgent initialized")

    def write(self, task: str, research: str, query: str) -> str:
        """
        Write a structured response based on research findings.

        Args:
            task: Writing task from supervisor plan
            research: Findings from the research agent
            query: Original user query

        Returns:
            Professionally written response string
        """
        logger.info(f"[Writer] Starting task: {task[:80]}...")

        full_prompt = f"{WRITER_SYSTEM}\n\n{WRITER_PROMPT.format(task=task, research=research, query=query)}"

        try:
            result = OllamaClient.invoke(self.model, full_prompt, temperature=0.7)
            logger.info(f"[Writer] Completed. Output length: {len(result)}")
            return result
        except Exception as e:
            logger.error(f"[Writer] Error: {e}")
            # Return research as fallback so pipeline doesn't break
            return f"**Response (raw research):**\n\n{research}"
