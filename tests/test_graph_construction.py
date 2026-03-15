"""
tests/test_graph_construction.py
Tests that the LangGraph is wired correctly via auto-discovery.
No LLM calls are made — only the graph topology is validated.
"""
import importlib
import pytest
from src.workflows.main_graph import build_ecosystem_graph, _load_agent_registry
from src.schemas.skills import discover_agent_skills, parse_skill_metadata


class TestAutoDiscovery:
    def test_registry_loads_all_agents(self):
        """_load_agent_registry must load every valid agent SKILL.md."""
        registry = _load_agent_registry()
        agent_dirs = discover_agent_skills()
        expected_names = {
            parse_skill_metadata(d).get("name")
            for d in agent_dirs
            if all(k in parse_skill_metadata(d) for k in ("module", "node"))
        }
        assert set(registry.keys()) == expected_names, (
            f"Registry mismatch. Expected: {expected_names}, Got: {set(registry.keys())}"
        )

    def test_registry_node_functions_are_callable(self):
        """Each registered agent must have a callable node function."""
        for name, (node_fn, tools) in _load_agent_registry().items():
            assert callable(node_fn), f"Node for '{name}' is not callable"

    def test_registry_tools_are_lists(self):
        """Each registered agent must export a list of tools."""
        for name, (node_fn, tools) in _load_agent_registry().items():
            assert isinstance(tools, list), f"Tools for '{name}' must be a list"
            assert len(tools) >= 1, f"Agent '{name}' must have at least 1 tool (activate_skill)"

    def test_agent_modules_import_cleanly(self):
        """All modules listed in agent SKILL.md files must be importable."""
        for skill_dir in discover_agent_skills():
            metadata = parse_skill_metadata(skill_dir)
            module_path = metadata.get("module")
            if module_path:
                mod = importlib.import_module(module_path)
                assert mod is not None


class TestGraphTopology:
    def test_graph_builds_without_error(self):
        """build_ecosystem_graph() must complete without raising any exception."""
        app = build_ecosystem_graph()
        assert app is not None

    def test_graph_has_lead_node(self):
        """Compiled graph must contain a 'lead' node."""
        app = build_ecosystem_graph()
        node_ids = {n for n in app.get_graph().nodes}
        assert "lead" in node_ids, f"'lead' not found in graph nodes: {node_ids}"

    def test_graph_has_tool_nodes(self):
        """Compiled graph must contain 'lead_tools' and one ToolNode per agent."""
        app = build_ecosystem_graph()
        node_ids = {n for n in app.get_graph().nodes}
        assert "lead_tools" in node_ids, "'lead_tools' not found in graph"
        for agent_name in _load_agent_registry():
            tools_key = f"{agent_name.lower()}_tools"
            assert tools_key in node_ids, f"'{tools_key}' not found in graph nodes"

    def test_graph_has_all_agent_nodes(self):
        """Compiled graph must contain a node for every auto-discovered agent."""
        app = build_ecosystem_graph()
        node_ids = {n for n in app.get_graph().nodes}
        for agent_name in _load_agent_registry():
            assert agent_name.lower() in node_ids, (
                f"Agent node '{agent_name.lower()}' not found in compiled graph"
            )
