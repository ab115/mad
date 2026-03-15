import os
import yaml
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Callable

AGENTS_SKILLS_DIR = "src/skills/agents"
TOOLS_SKILLS_DIR = "src/skills/tools"


class AgentDefinition(BaseModel):
    """Defines the environment the Agent operates in."""
    model_config = ConfigDict(protected_namespaces=(), arbitrary_types_allowed=True)
    name: str
    role: str
    environment_tools: List[Callable]


def _scan_for_skills(base_dir: str) -> List[str]:
    """Internal: scans a directory for folders containing a SKILL.md file."""
    discovered = []
    if not os.path.exists(base_dir):
        return discovered
    for item in sorted(os.listdir(base_dir)):
        skill_dir = os.path.join(base_dir, item)
        if os.path.isdir(skill_dir) and os.path.exists(os.path.join(skill_dir, "SKILL.md")):
            discovered.append(skill_dir)
    return discovered


def discover_agent_skills() -> List[str]:
    """
    Step 1 (AgentSkills spec): Discover sub-agent skills dynamically.
    Scans `src/skills/agents/` for valid SKILL.md bundles.
    Used by the Lead Orchestrator.
    """
    return _scan_for_skills(AGENTS_SKILLS_DIR)


def discover_tool_skills() -> List[str]:
    """
    Step 1 (AgentSkills spec): Discover tool skills dynamically.
    Scans `src/skills/tools/` for valid SKILL.md bundles.
    Used by individual sub-agents (e.g., Requirements, Architect).
    """
    return _scan_for_skills(TOOLS_SKILLS_DIR)


def parse_skill_metadata(skill_dir: str) -> dict:
    """Tier 1: Parses only the YAML frontmatter (name + description) for Progressive Disclosure."""
    skill_md_path = os.path.join(skill_dir, "SKILL.md")
    if not os.path.exists(skill_md_path):
        raise FileNotFoundError(f"SKILL.md not found in {skill_dir}")
    with open(skill_md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    if not content.startswith("---"):
        raise ValueError("SKILL.md must start with YAML frontmatter '---'")
    parts = content.split("---", 2)
    return yaml.safe_load(parts[1])


def get_available_skills_xml(skill_dirs: List[str]) -> str:
    """
    Tier 1: Builds the XML block of available skills for the system prompt.
    Only names + descriptions are exposed (Progressive Disclosure).
    """
    xml_parts = ["<available_skills>"]
    for skill_dir in skill_dirs:
        try:
            metadata = parse_skill_metadata(skill_dir)
            name = metadata.get("name", os.path.basename(skill_dir))
            desc = metadata.get("description", "")
            xml_parts.append(f'  <skill name="{name}">\n    {desc}\n  </skill>')
        except Exception as e:
            print(f"Warning: Could not parse skill at {skill_dir}: {e}")
    xml_parts.append("</available_skills>")
    return "\n".join(xml_parts)


def activate_skill_content(skill_dir: str) -> str:
    """
    Tier 2: Loads the full SKILL.md body when a skill is explicitly activated.
    Wraps content in <skill_content> tags per the agentskills.io specification.
    """
    skill_md_path = os.path.join(skill_dir, "SKILL.md")
    if not os.path.exists(skill_md_path):
        raise FileNotFoundError(f"SKILL.md not found in {skill_dir}")
    with open(skill_md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    parts = content.split("---", 2)
    name = yaml.safe_load(parts[1]).get("name", "unknown")
    body = parts[2].strip() if len(parts) > 2 else ""

    # List bundled resources per agentskills.io spec
    resources = ""
    for r_dir in ["scripts", "references", "assets"]:
        r_path = os.path.join(skill_dir, r_dir)
        if os.path.isdir(r_path):
            for file in os.listdir(r_path):
                resources += f"    <file>{r_dir}/{file}</file>\n"
    resources_xml = f"  <skill_resources>\n{resources}  </skill_resources>\n" if resources else ""

    absolute_dir = os.path.abspath(skill_dir)
    return f"""<skill_content name="{name}">
{body}

Skill directory: {absolute_dir}
Relative paths in this skill are relative to the skill directory.
{resources_xml}</skill_content>"""


def activate_skill_by_name(skill_name: str, search_dirs: List[str]) -> str:
    """
    Finds a skill by its SKILL.md `name` field among the given directories
    and returns its Tier 2 content. Raises ValueError if not found.
    """
    for skill_dir in search_dirs:
        try:
            metadata = parse_skill_metadata(skill_dir)
            if metadata.get("name") == skill_name:
                return activate_skill_content(skill_dir)
        except Exception:
            continue
    raise ValueError(f"Skill '{skill_name}' not found in the provided directories.")
