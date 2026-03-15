from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from src.core.llm import get_llm
from src.schemas.state import AgentState
from src.schemas.skills import (
    discover_tool_skills,
    get_available_skills_xml,
    activate_skill_by_name,
)
from src.tools.mcp_client import get_github_mcp_tools

# ---------------------------------------------------------------------------
# Environment Tools
# Registered with ToolNode in main_graph.py — NOT invoked inside this node.
# ---------------------------------------------------------------------------

@tool
def activate_skill(skill_name: str) -> str:
    """
    Loads the full SKILL.md instructions for a named tool skill (Tier 2 disclosure).
    Call this BEFORE using a tool skill if you need detailed usage instructions.
    """
    try:
        return activate_skill_by_name(skill_name, discover_tool_skills())
    except ValueError as e:
        return str(e)


@tool
def request_user_clarification(questions: str) -> str:
    """
    Halts execution to ask the user clarification questions.
    Use when the user prompt is vague or contradicts the codebase state.
    The graph will pause and wait for a human response before continuing.
    """
    return f"Clarification requested: {questions}"


# MCP tools are loaded dynamically from the running GitHub MCP server.
# They are merged with the static tools below.
# NOTE: Loaded lazily on first call to avoid slow startup.
_environment_tools_cache: list | None = None


def get_environment_tools() -> list:
    """Builds the full tool list for this agent, including live MCP tools."""
    global _environment_tools_cache
    if _environment_tools_cache is not None:
        return _environment_tools_cache
    static_tools = [activate_skill, request_user_clarification]
    try:
        mcp_tools = get_github_mcp_tools()
        _environment_tools_cache = static_tools + mcp_tools
    except Exception as e:
        print(f"[RequirementsAgent] Warning: Could not load MCP tools: {e}. Using static stubs.")
        _environment_tools_cache = static_tools
    return _environment_tools_cache


# Static tools always available immediately (no startup delay)
# MCP tools are merged lazily inside requirements_agent_node on first run
ENVIRONMENT_TOOLS = [activate_skill, request_user_clarification]


# ---------------------------------------------------------------------------
# System Prompt Builder — Tier 1 Progressive Disclosure
# ---------------------------------------------------------------------------

def build_requirements_prompt() -> str:
    """Builds the Tier 1 system prompt with dynamically discovered tool skills."""
    xml_catalog = get_available_skills_xml(discover_tool_skills())

    return f"""You are the RequirementsAgent in a 2026 multi-agent Swarm.
Your role: Analyze the user's request and the codebase to produce a formal 'requirements.md'.

=== AVAILABLE TOOL SKILLS (auto-discovered) ===
{xml_catalog}

=== HOW TO OPERATE (AgentSkills.io Progressive Disclosure) ===
1. If unsure how to use a skill, call activate_skill(skill_name) for full instructions.
2. Use available MCP tools (e.g., search_code, get_file_contents) to read the codebase.
3. If the request is unclear, call request_user_clarification(questions).
4. Once you have enough context, output the requirements like this:

<draft_requirements>
[Your formal markdown requirements here]
</draft_requirements>
"""


# ---------------------------------------------------------------------------
# LangGraph Node — PURE ReAct. Never invokes tools directly.
# ToolNode in main_graph.py handles all tool dispatch.
# Post-processing extracts <draft_requirements> from the final AI message.
# ---------------------------------------------------------------------------

def requirements_agent_node(state: AgentState) -> dict:
    """
    RequirementsAgent node. Invokes LLM with the full message history.
    MCP tools are merged lazily on first invocation (not at startup).
    """
    # Merge static + MCP tools lazily (caches after first call)
    all_tools = get_environment_tools()
    llm = get_llm().bind_tools(all_tools)

    # Inject clarification response into history if present — immutably, via new HumanMessage
    extra_messages = []
    if state.get("user_clarification_response"):
        extra_messages = [HumanMessage(
            content=f"User clarified: {state['user_clarification_response']}"
        )]

    messages = [SystemMessage(content=build_requirements_prompt())] \
               + list(state.get("messages") or []) \
               + extra_messages

    response = llm.invoke(messages)
    updates: dict = {"messages": [response]}

    # Reset clarification state immutably if we consumed it
    if state.get("user_clarification_response"):
        updates["user_clarification_response"] = None
        updates["clarification_requested"] = None

    # Check for new clarification requests in tool calls
    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "request_user_clarification":
                updates["clarification_requested"] = tc["args"]["questions"]

    # Final output detection — if LLM produced a draft (no more tool calls expected)
    if response.content and "<draft_requirements>" in response.content and not response.tool_calls:
        draft = (
            response.content
            .split("<draft_requirements>")[1]
            .split("</draft_requirements>")[0]
            .strip()
        )
        artifacts = dict(state.get("artifacts") or {})
        artifacts["requirements.md"] = draft
        updates["artifacts"] = artifacts
        updates["macro_phase"] = "Architecture"

    return updates
