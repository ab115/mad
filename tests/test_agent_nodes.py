"""
tests/test_agent_nodes.py
Unit tests for agent node behaviour using a mocked LLM.
No proxy or real API keys needed.
"""
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage
from src.agents.requirements import requirements_agent_node, ENVIRONMENT_TOOLS, build_requirements_prompt
from src.agents.lead import lead_orchestrator_node, LEAD_TOOLS, build_lead_system_prompt


def _base_state(**overrides):
    """Returns a minimal valid AgentState for testing."""
    return {
        "messages": [],
        "active_agent": None,
        "artifacts": {},
        "clarification_requested": None,
        "user_clarification_response": None,
        "repository_path": None,
        "macro_phase": "Requirements",
        **overrides,
    }


class TestRequirementsAgentNode:
    def test_system_prompt_contains_skill_catalog(self):
        """System prompt must include <available_skills> XML block."""
        prompt = build_requirements_prompt()
        assert "<available_skills>" in prompt
        assert "activate_skill" in prompt

    def test_node_returns_messages_key(self):
        """Node must always return a dict with a 'messages' key."""
        mock_response = AIMessage(content="Working on it...", tool_calls=[])
        with patch("src.agents.requirements.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = mock_response
            mock_get_llm.return_value = mock_llm
            result = requirements_agent_node(_base_state())
        assert "messages" in result
        assert result["messages"][0] == mock_response

    def test_node_extracts_draft_requirements(self):
        """Node must extract artifact when <draft_requirements> tag is in response."""
        content = "<draft_requirements>\n# Feature X\n- A\n- B\n</draft_requirements>"
        mock_response = AIMessage(content=content, tool_calls=[])
        with patch("src.agents.requirements.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = mock_response
            mock_get_llm.return_value = mock_llm
            result = requirements_agent_node(_base_state())
        assert "artifacts" in result
        assert "requirements.md" in result["artifacts"]
        assert "Feature X" in result["artifacts"]["requirements.md"]
        assert result["macro_phase"] == "Architecture"

    def test_node_does_not_mutate_state(self):
        """Node must return a new dict — never mutate the input state."""
        state = _base_state()
        original_messages = list(state["messages"])
        mock_response = AIMessage(content="ok", tool_calls=[])
        with patch("src.agents.requirements.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = mock_response
            mock_get_llm.return_value = mock_llm
            requirements_agent_node(state)
        assert list(state["messages"]) == original_messages, "State was mutated!"

    def test_clarification_response_injected_immutably(self):
        """Clarification response must be injected as a new HumanMessage, state not mutated."""
        state = _base_state(user_clarification_response="It should use REST not GraphQL")
        mock_response = AIMessage(content="ok", tool_calls=[])
        with patch("src.agents.requirements.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = mock_response
            mock_get_llm.return_value = mock_llm
            result = requirements_agent_node(state)
        # State must request a reset of clarification fields via updates dict
        assert result.get("user_clarification_response") is None
        assert result.get("clarification_requested") is None
        # Original state must not be mutated
        assert state["user_clarification_response"] == "It should use REST not GraphQL"


class TestLeadOrchestratorNode:
    def test_system_prompt_contains_skill_catalog(self):
        """Lead system prompt must include the agent catalog XML."""
        state = _base_state()
        prompt = build_lead_system_prompt(state)
        assert "<available_skills>" in prompt
        assert "RequirementsAgent" in prompt

    def test_node_returns_messages_key(self):
        """Lead node must always return a dict with a 'messages' key."""
        mock_response = AIMessage(content="END", tool_calls=[])
        with patch("src.agents.lead.get_llm") as mock_get_llm:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = mock_response
            mock_get_llm.return_value = mock_llm
            result = lead_orchestrator_node(_base_state())
        assert "messages" in result
        assert result["messages"][0] == mock_response

    def test_lead_tools_exported(self):
        """LEAD_TOOLS must contain activate_skill and delegate_task."""
        tool_names = {t.name for t in LEAD_TOOLS}
        assert "activate_skill" in tool_names
        assert "delegate_task" in tool_names
