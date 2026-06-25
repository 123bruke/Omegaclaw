"""
Workflow Integration Tests
Tests the full LangGraph pipeline with mocked agents.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestOmegaClawWorkflow:

    def _mock_agents(self):
        """Return a dict of MagicMock agents matching agent interface."""
        supervisor = MagicMock()
        supervisor.analyze.return_value = {
            "intent": "Explain ML",
            "subtasks": [
                {"agent": "research", "task": "Research ML"},
                {"agent": "writer",   "task": "Write response"},
                {"agent": "reviewer", "task": "Review draft"},
                {"agent": "memory",   "task": "Store interaction"},
            ],
        }

        research = MagicMock()
        research.research.return_value = "ML research findings..."

        writer = MagicMock()
        writer.write.return_value = "# Machine Learning\n\nML is a field..."

        reviewer = MagicMock()
        reviewer.review.return_value = "# Machine Learning\n\nML is an improved field..."

        memory = MagicMock()
        memory.retrieve_context.return_value = {
            "conversation": "No previous context.",
            "semantic": "",
        }
        memory.store_interaction.return_value = "Summary stored."

        return supervisor, research, writer, reviewer, memory

    @patch("core.workflow.SupervisorAgent")
    @patch("core.workflow.ResearchAgent")
    @patch("core.workflow.WriterAgent")
    @patch("core.workflow.ReviewerAgent")
    @patch("core.workflow.MemoryAgent")
    def test_full_pipeline_runs(self, MockMemory, MockReviewer, MockWriter, MockResearch, MockSupervisor):
        supervisor, research, writer, reviewer, memory = self._mock_agents()
        MockSupervisor.return_value = supervisor
        MockResearch.return_value = research
        MockWriter.return_value = writer
        MockReviewer.return_value = reviewer
        MockMemory.return_value = memory

        from core.workflow import OmegaClawWorkflow
        workflow = OmegaClawWorkflow()
        state = workflow.run(query="Explain Machine Learning", session_id="test-001")

        assert state["final_response"] != ""
        assert state["error"] is None
        assert "research_output" in state
        assert "writer_output" in state
        assert "reviewer_output" in state
        assert "memory_summary" in state

    @patch("core.workflow.SupervisorAgent")
    @patch("core.workflow.ResearchAgent")
    @patch("core.workflow.WriterAgent")
    @patch("core.workflow.ReviewerAgent")
    @patch("core.workflow.MemoryAgent")
    def test_pipeline_returns_error_on_exception(
        self, MockMemory, MockReviewer, MockWriter, MockResearch, MockSupervisor
    ):
        supervisor, research, writer, reviewer, memory = self._mock_agents()
        research.research.side_effect = Exception("Research failure")
        MockSupervisor.return_value = supervisor
        MockResearch.return_value = research
        MockWriter.return_value = writer
        MockReviewer.return_value = reviewer
        MockMemory.return_value = memory

        from core.workflow import OmegaClawWorkflow
        workflow = OmegaClawWorkflow()
        state = workflow.run(query="Test query", session_id="err-001")

        # Should not raise — should return error in state
        assert "final_response" in state


class TestAgentManager:

    def test_register_and_retrieve(self):
        from core.agent_manager import AgentManager
        manager = AgentManager()
        mock_agent = MagicMock()
        manager.register("test_agent", mock_agent)
        assert manager.get("test_agent") is mock_agent

    def test_get_unknown_agent_raises(self):
        from core.agent_manager import AgentManager
        manager = AgentManager()
        with pytest.raises(KeyError):
            manager.get("nonexistent")

    def test_execute_task_calls_method(self):
        from core.agent_manager import AgentManager
        manager = AgentManager()
        mock_agent = MagicMock()
        mock_agent.do_thing.return_value = "result"
        manager.register("mock", mock_agent)
        result = manager.execute_task("mock", "do_thing", x=1, y=2)
        assert result == "result"
        mock_agent.do_thing.assert_called_once_with(x=1, y=2)


class TestConversationMemory:

    def test_add_and_retrieve(self):
        from memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(max_turns=10)
        mem.add_turn("s1", "user", "Hello")
        mem.add_turn("s1", "assistant", "Hi there")
        history = mem.get_history("s1")
        assert len(history) == 2
        assert history[0].role == "user"

    def test_context_format(self):
        from memory.conversation_memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s2", "user", "What is AI?")
        ctx = mem.format_context("s2")
        assert "What is AI?" in ctx

    def test_clear_session(self):
        from memory.conversation_memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s3", "user", "test")
        mem.clear_session("s3")
        assert mem.get_history("s3") == []

    def test_sliding_window(self):
        from memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(max_turns=3)
        for i in range(5):
            mem.add_turn("s4", "user", f"Message {i}")
        assert len(mem.get_history("s4")) == 3
