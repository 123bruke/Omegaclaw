"""
OmegaClaw Configuration Module
Loads environment variables and defines system-wide settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Ollama settings
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    SUPERVISOR_MODEL: str = os.getenv("SUPERVISOR_MODEL", "llama3")
    RESEARCH_MODEL: str = os.getenv("RESEARCH_MODEL", "mistral")
    WRITER_MODEL: str = os.getenv("WRITER_MODEL", "llama3")
    REVIEWER_MODEL: str = os.getenv("REVIEWER_MODEL", "qwen3")
    MEMORY_MODEL: str = os.getenv("MEMORY_MODEL", "mistral")

    # ChromaDB settings
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "omegaclaw_memory")

    # API settings
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_RELOAD: bool = os.getenv("API_RELOAD", "true").lower() == "true"

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "omegaclaw.log")

    # Memory
    MAX_CONVERSATION_HISTORY: int = int(os.getenv("MAX_CONVERSATION_HISTORY", "20"))
    MEMORY_TOP_K: int = int(os.getenv("MEMORY_TOP_K", "5"))


config = Config()
