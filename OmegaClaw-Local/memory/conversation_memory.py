"""
Conversation Memory
Manages short-term in-process conversation history with a sliding window.
"""

import logging
from collections import deque
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    role: str          # "user" or "assistant"
    content: str
    session_id: str


class ConversationMemory:
    """Sliding-window conversation history per session."""

    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self._history: dict[str, deque[ConversationTurn]] = {}

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        if session_id not in self._history:
            self._history[session_id] = deque(maxlen=self.max_turns)
        self._history[session_id].append(
            ConversationTurn(role=role, content=content, session_id=session_id)
        )
        logger.debug(f"[Memory] Added {role} turn to session {session_id}")

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        return list(self._history.get(session_id, []))

    def format_context(self, session_id: str) -> str:
        """Return conversation history as a formatted string for prompt injection."""
        turns = self.get_history(session_id)
        if not turns:
            return "No previous conversation."
        lines = []
        for t in turns:
            lines.append(f"{t.role.capitalize()}: {t.content[:500]}")
        return "\n".join(lines)

    def clear_session(self, session_id: str) -> None:
        self._history.pop(session_id, None)
        logger.info(f"[Memory] Cleared session {session_id}")

    def session_count(self) -> int:
        return len(self._history)


# Module-level singleton
conversation_memory = ConversationMemory()
