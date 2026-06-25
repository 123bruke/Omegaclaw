"""
Agent Unit Tests
Tests individual agents with mocked LLM calls.
"""

import pytest
from unittest.mock import patch, MagicMock


# ─── Supervisor ────────────────────────────────────────────────────────────────

class TestSupervisorAgent:

    @patch("agents.supervisor_agent.OllamaClient.invoke")
    def test_analyze_returns_plan(self, mock_invoke):
        mock_invoke.return_value = '{"intent": "Explain ML", "subtasks": [{"agent": "research", "task": "Research ML"}, {"agent": "writer", "task": "Write response"}, {"agent": "reviewer", "task": "Review"}, {"agent": "memory", "task": "Store"}]}'
        from agents.supervisor_agent import SupervisorAgent
        agent = SupervisorAgent()
        plan = agent.analyze("Explain Machine Learning")
        assert plan["intent"] == "Explain ML"
        assert len(plan["subtasks"]) == 4

    @patch("agents.supervisor_agent.OllamaClient.invoke")
    def test_analyze_falls_back_on_bad_json(self, mock_invoke):
        mock_invoke.return_value = "This is not JSON at all."
        from agents.supervisor_agent import SupervisorAgent
        agent = SupervisorAgent()
        plan = agent.analyze("test query")
        # Should return default plan, not raise
        assert "subtasks" in plan
        assert len(plan["subtasks"]) > 0

    @patch("agents.supervisor_agent.OllamaClient.invoke")
    def test_analyze_extracts_json_from_markdown(self, mock_invoke):
        mock_invoke.return_value = '```json\n{"intent": "Test", "subtasks": [{"agent": "research", "task": "t"}]}\n```'
        from agents.supervisor_agent import SupervisorAgent
        agent = SupervisorAgent()
        plan = agent.analyze("test")
        assert plan["intent"] == "Test"


# ─── Research ──────────────────────────────────────────────────────────────────

class TestResearchAgent:

    @patch("agents.research_agent.OllamaClient.invoke")
    def test_research_returns_string(self, mock_invoke):
        mock_invoke.return_value = "Detailed research findings about ML..."
        from agents.research_agent import ResearchAgent
        agent = ResearchAgent()
        result = agent.research(task="Research ML", query="Explain ML")
        assert isinstance(result, str)
        assert len(result) > 0

    @patch("agents.research_agent.OllamaClient.invoke")
    def test_research_handles_error(self, mock_invoke):
        mock_invoke.side_effect = Exception("Connection error")
        from agents.research_agent import ResearchAgent
        agent = ResearchAgent()
        result = agent.research(task="Research ML", query="Explain ML")
        assert "error" in result.lower()


# ─── Writer ────────────────────────────────────────────────────────────────────

class TestWriterAgent:

    @patch("agents.writer_agent.OllamaClient.invoke")
    def test_write_returns_string(self, mock_invoke):
        mock_invoke.return_value = "# Machine Learning\n\nML is a subset of AI..."
        from agents.writer_agent import WriterAgent
        agent = WriterAgent()
        result = agent.write(task="Write about ML", research="ML facts...", query="Explain ML")
        assert isinstance(result, str)
        assert len(result) > 0

    @patch("agents.writer_agent.OllamaClient.invoke")
    def test_write_falls_back_to_research_on_error(self, mock_invoke):
        mock_invoke.side_effect = Exception("LLM error")
        from agents.writer_agent import WriterAgent
        agent = WriterAgent()
        result = agent.write(task="Write about ML", research="The raw research", query="Explain ML")
        assert "The raw research" in result


# ─── Reviewer ──────────────────────────────────────────────────────────────────

class TestReviewerAgent:

    @patch("agents.reviewer_agent.OllamaClient.invoke")
    def test_review_returns_improved_response(self, mock_invoke):
        mock_invoke.return_value = "Improved and polished response..."
        from agents.reviewer_agent import ReviewerAgent
        agent = ReviewerAgent()
        result = agent.review(task="Review", draft="Draft response", query="Explain ML")
        assert result == "Improved and polished response..."

    @patch("agents.reviewer_agent.OllamaClient.invoke")
    def test_review_returns_draft_on_error(self, mock_invoke):
        mock_invoke.side_effect = Exception("LLM unavailable")
        from agents.reviewer_agent import ReviewerAgent
        agent = ReviewerAgent()
        result = agent.review(task="Review", draft="Original draft", query="Explain ML")
        assert result == "Original draft"


# ─── Memory ────────────────────────────────────────────────────────────────────

class TestMemoryAgent:

    @patch("agents.memory_agent.OllamaClient.invoke")
    @patch("agents.memory_agent.vector_store")
    def test_store_interaction_returns_summary(self, mock_vs, mock_invoke):
        mock_invoke.return_value = "Summary of interaction"
        mock_vs.store.return_value = "doc-id-123"
        mock_vs.count.return_value = 1
        from agents.memory_agent import MemoryAgent
        agent = MemoryAgent()
        summary = agent.store_interaction(
            task="Store",
            query="Explain ML",
            final_response="ML is...",
            session_id="test-session",
        )
        assert isinstance(summary, str)

    def test_retrieve_context_returns_dict(self):
        from agents.memory_agent import MemoryAgent
        agent = MemoryAgent()
        ctx = agent.retrieve_context("ML query", "new-session")
        assert "conversation" in ctx
        assert "semantic" in ctx
