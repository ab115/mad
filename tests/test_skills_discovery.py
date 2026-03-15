"""
tests/test_skills_discovery.py
Unit tests for the AgentSkills auto-discovery system.
No LLM or proxy required — runs entirely offline.
"""
import os
import pytest
from src.schemas.skills import (
    discover_agent_skills,
    discover_tool_skills,
    parse_skill_metadata,
    get_available_skills_xml,
    activate_skill_by_name,
)


class TestSkillDiscovery:
    def test_agent_skills_discovered(self):
        """At least the RequirementsAgent SKILL.md must be found."""
        dirs = discover_agent_skills()
        assert len(dirs) >= 1, "Expected at least 1 agent skill directory"

    def test_tool_skills_discovered(self):
        """At least codebase-analysis and human-clarification must be found."""
        dirs = discover_tool_skills()
        assert len(dirs) >= 2, "Expected at least 2 tool skill directories"

    def test_agent_skill_has_required_fields(self):
        """Every agent SKILL.md must have name, description, module, node."""
        for skill_dir in discover_agent_skills():
            metadata = parse_skill_metadata(skill_dir)
            for field in ("name", "description", "module", "node"):
                assert field in metadata, (
                    f"SKILL.md in {skill_dir} is missing required field: '{field}'"
                )

    def test_tool_skill_has_required_fields(self):
        """Every tool SKILL.md must have name and description."""
        for skill_dir in discover_tool_skills():
            metadata = parse_skill_metadata(skill_dir)
            for field in ("name", "description"):
                assert field in metadata, (
                    f"SKILL.md in {skill_dir} is missing required field: '{field}'"
                )

    def test_requirements_agent_metadata(self):
        """RequirementsAgent SKILL.md must have correct module path."""
        dirs = discover_agent_skills()
        req_dir = next(
            (d for d in dirs if parse_skill_metadata(d).get("name") == "RequirementsAgent"),
            None,
        )
        assert req_dir is not None, "RequirementsAgent not found in agent skills"
        metadata = parse_skill_metadata(req_dir)
        assert metadata["module"] == "src.agents.requirements"
        assert metadata["node"] == "requirements_agent_node"

    def test_xml_catalog_is_well_formed(self):
        """Tier 1 XML catalog must contain <available_skills> and one <skill> per agent."""
        xml = get_available_skills_xml(discover_agent_skills())
        assert "<available_skills>" in xml
        assert "</available_skills>" in xml
        for skill_dir in discover_agent_skills():
            name = parse_skill_metadata(skill_dir).get("name", "")
            assert f'name="{name}"' in xml, f"Expected skill '{name}' in XML catalog"

    def test_activate_skill_by_name_loads_body(self):
        """Tier 2 activation must return <skill_content> wrapper with the skill body."""
        dirs = discover_agent_skills()
        name = parse_skill_metadata(dirs[0]).get("name")
        content = activate_skill_by_name(name, dirs)
        assert f'<skill_content name="{name}">' in content
        assert "</skill_content>" in content

    def test_activate_unknown_skill_raises(self):
        """Activating an unknown skill name must raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            activate_skill_by_name("NonExistentAgent", discover_agent_skills())
