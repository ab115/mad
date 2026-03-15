from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from src.core.llm import get_llm
from src.schemas.state import AgentState
from src.schemas.skills import (
    discover_agent_skills,
    get_available_skills_xml,
    activate_skill_by_name,
)

# ---------------------------------------------------------------------------
# Tools the Lead Orchestrator is allowed to call
# These are passed to ToolNode in main_graph.py — NOT invoked here directly
# ---------------------------------------------------------------------------

@tool
def activate_skill(skill_name: str) -> str:
    """
    Loads the full SKILL.md instructions for a discovered sub-agent skill.
    Call this BEFORE delegating if you need full details on what the skill does.
    """
    try:
        return activate_skill_by_name(skill_name, discover_agent_skills())
    except ValueError as e:
        return str(e)


@tool
def delegate_task(skill_name: str, task_instructions: str) -> str:
    """
    Delegates a decomposed task to the sub-agent that owns the named skill.
    skill_name must exactly match the 'name' field in that skill's SKILL.md frontmatter.
    """
    # The real routing happens via `active_agent` in the graph router.
    # This tool's return value is appended as a ToolMessage to the message history.
    return f"Task delegated to {skill_name}: {task_instructions}"


LEAD_TOOLS = [activate_skill, delegate_task]


# ---------------------------------------------------------------------------
# Dynamic prompt — scans only src/skills/agents/ at each invocation
# ---------------------------------------------------------------------------

def build_lead_system_prompt(state: AgentState) -> str:
    """Tier 1 Progressive Disclosure — injects only name+description for each sub-agent."""
    agent_skill_dirs = discover_agent_skills()
    xml_catalog = get_available_skills_xml(agent_skill_dirs)

    current_artifacts = list((state.get("artifacts") or {}).keys())
    current_phase = state.get("macro_phase", "Requirements")

    return f"""You are the Lead Orchestrator of a 2026 multi-agent Swarm.
Your job: decompose the user's goal and delegate tasks to specialized sub-agents.

=== AGENTSKILLS CATALOG (auto-discovered) ===
Tier 1: Only names + descriptions shown. Call activate_skill(name) for full instructions.

{xml_catalog}

=== CURRENT STATE ===
Phase     : {current_phase}
Artifacts : {current_artifacts if current_artifacts else "None yet"}

=== INSTRUCTIONS ===
1. Identify the skill that matches the current phase.
2. Optionally call activate_skill(skill_name) to read its full instructions.
3. Call delegate_task(skill_name, task_instructions) to route work.
4. If all artifacts are present and complete, respond with just: END
"""


# ---------------------------------------------------------------------------
# LangGraph Node — PURE ReAct: only invokes LLM, never executes tools itself.
# Tool dispatch happens via ToolNode in main_graph.py.
# ---------------------------------------------------------------------------

def lead_orchestrator_node(state: AgentState) -> dict:
    """
    Lead Orchestrator node. Invokes LLM and returns updates.
    If LLM calls delegate_task, we update 'active_agent' in state immediately
    so the router can dispatch to the correct sub-agent.
    """
    llm = get_llm().bind_tools(LEAD_TOOLS)

    messages = [
        SystemMessage(content=build_lead_system_prompt(state)),
    ] + list(state.get("messages") or [])

    response = llm.invoke(messages)
    
    updates = {"messages": [response]}
    
    # 1. Handle Termination ('END' signal)
    if response.content and "END" in response.content.upper():
        updates["active_agent"] = "END"
        return updates

    # 2. Delegation Logic: extract active_agent from tool_calls
    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "delegate_task":
                updates["active_agent"] = tc["args"]["skill_name"]
            elif tc["name"] == "activate_skill":
                updates["active_agent"] = "Lead"

    return updates
