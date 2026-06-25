"""
Ollama LLM Client
Wraps LangChain's Ollama integration with retry logic, logging, and model switching.
"""

import logging
from typing import Optional
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseLLM
from core.config import config

logger = logging.getLogger(__name__)


class OllamaClient:
    """Centralized Ollama LLM client with per-model instantiation."""

    _instances: dict[str, OllamaLLM] = {}

    @classmethod
    def get_model(cls, model_name: str, temperature: float = 0.7) -> OllamaLLM:
        """Return a cached OllamaLLM instance for the given model name."""
        key = f"{model_name}_{temperature}"
        if key not in cls._instances:
            logger.info(f"Initializing Ollama model: {model_name}")
            cls._instances[key] = OllamaLLM(
                model=model_name,
                base_url=config.OLLAMA_BASE_URL,
                temperature=temperature,
            )
        return cls._instances[key]

    @classmethod
    def invoke(cls, model_name: str, prompt: str, temperature: float = 0.7) -> str:
        """Invoke a model with a plain string prompt and return the response."""
        try:
            llm = cls.get_model(model_name, temperature)
            logger.debug(f"[{model_name}] Invoking with prompt length={len(prompt)}")
            response = llm.invoke(prompt)
            logger.debug(f"[{model_name}] Response length={len(str(response))}")
            return str(response)
        except Exception as e:
            logger.error(f"[{model_name}] Error during invoke: {e}")
            raise


def get_supervisor_llm() -> OllamaLLM:
    return OllamaClient.get_model(config.SUPERVISOR_MODEL)


def get_research_llm() -> OllamaLLM:
    return OllamaClient.get_model(config.RESEARCH_MODEL)


def get_writer_llm() -> OllamaLLM:
    return OllamaClient.get_model(config.WRITER_MODEL)


def get_reviewer_llm() -> OllamaLLM:
    return OllamaClient.get_model(config.REVIEWER_MODEL, temperature=0.3)


def get_memory_llm() -> OllamaLLM:
    return OllamaClient.get_model(config.MEMORY_MODEL, temperature=0.2)
