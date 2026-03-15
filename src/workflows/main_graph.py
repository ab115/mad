"""
main_graph.py — 2026 MAD Swarm Ecosystem Graph

Zero manual registration required. To add a new agent:
  1. Create src/skills/agents/<name>/SKILL.md with module/node/tools fields
  2. Create src/agents/<name>.py
  Done. The graph discovers and wires it automatically.
"""
import importlib
import os
from functools import wraps

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from src.schemas.state import AgentState
from src.schemas.skills import discover_agent_skills, parse_skill_metadata
from src.agents.lead import lead_orchestrator_node, LEAD_TOOLS


# ---------------------------------------------------------------------------
# Auto-Discovery: scan src/skills/agents/, import each agent dynamically
# ---------------------------------------------------------------------------

def _load_agent_registry() -> dict:
    """
    Scans `src/skills/agents/` for SKILL.md files and dynamically imports
    each agent's node function and tool list using the metadata fields:
      - `name`   : matches the skill name used by the Lead's delegate_task
      - `module` : Python module path (e.g., src.agents.requirements)
      - `node`   : function name of the LangGraph node (e.g., requirements_agent_node)
      - `tools`  : exported tools list variable name (e.g., ENVIRONMENT_TOOLS)

    Returns:
        dict[str, tuple[Callable, list]]: {AgentName: (node_fn, tools_list)}
    """
    registry = {}

    for skill_dir in discover_agent_skills():
        try:
            metadata = parse_skill_metadata(skill_dir)
            agent_name = metadata.get("name")
            module_path = metadata.get("module")
            node_name = metadata.get("node")
            tools_name = metadata.get("tools", "ENVIRONMENT_TOOLS")

            if not all([agent_name, module_path, node_name]):
                print(f"[AutoDiscovery] Skipping {skill_dir}: missing name/module/node in SKILL.md")
                continue

            # Dynamically import the agent module
            module = importlib.import_module(module_path)
            node_fn = getattr(module, node_name)
            tools_list = getattr(module, tools_name, [])

            registry[agent_name] = (node_fn, tools_list)
            print(f"[AutoDiscovery] Registered: {agent_name} from {module_path}.{node_name}")

        except Exception as e:
            print(f"[AutoDiscovery] Failed to load agent from {skill_dir}: {e}")

    return registry


# ---------------------------------------------------------------------------
# Debug Instrumentation — wrap node functions with event bus callbacks
# ---------------------------------------------------------------------------

def _make_debug_node(node_fn, node_name: str):
    """Wraps a LangGraph node to publish debug events. Fails silently if bus unavailable."""
    @wraps(node_fn)
    def wrapper(state: AgentState) -> dict:
        thread_id = state.get("thread_id", "default")
        try:
            from src.debug.graph_callbacks import on_node_start
            on_node_start(node_name, thread_id, dict(state))
        except Exception:
            pass
        updates = node_fn(state)
        try:
            from src.debug.graph_callbacks import on_node_end
            on_node_end(node_name, thread_id, dict(state), updates or {})
        except Exception:
            pass
        return updates
    return wrapper


# ---------------------------------------------------------------------------
# Router helpers
# ---------------------------------------------------------------------------

def _resolve_next_node(state: AgentState, registry: dict) -> str:
    """Reads `active_agent` from state and maps it to a graph node key."""
    next_agent = state.get("active_agent", "END")
    if not next_agent or next_agent == "END":
        return END
    if next_agent == "Lead":
        return "lead"
    if next_agent in registry:
        return next_agent.lower()
    print(f"[Router] Unknown agent '{next_agent}' — terminating.")
    return END


def _make_lead_router(registry: dict):
    """Returns a closure that routes the Lead's output using the loaded registry."""
    def _lead_route(state: AgentState):
        tc = tools_condition(state)
        if tc == "tools":
            return "lead_tools"
        return _resolve_next_node(state, registry)
    return _lead_route


# ---------------------------------------------------------------------------
# Graph construction — fully automatic
# ---------------------------------------------------------------------------

def build_ecosystem_graph():
    """
    Builds the 2026 MAD Swarm ecosystem graph.

    Agents are auto-discovered from src/skills/agents/ SKILL.md files.
    No manual NODE_REGISTRY needed. Simply add a SKILL.md + agent module.

    Graph topology per agent:
      agent_node ↔ agent_tools   (ReAct inner loop via tools_condition)
      agent_node → lead           (handoff when done: {END: "lead"})
      lead ↔ lead_tools           (ReAct inner loop for activate_skill)
      lead → agent_node           (delegation via delegate_task)
    """
    # 1. Discover all agents
    registry = _load_agent_registry()

    workflow = StateGraph(AgentState)

    # 2. Lead + its ToolNode (always present)
    workflow.add_node("lead", _make_debug_node(lead_orchestrator_node, "lead"))
    workflow.add_node("lead_tools", ToolNode(LEAD_TOOLS))
    workflow.add_edge("lead_tools", "lead")

    # 3. Auto-register all discovered agent nodes + their ToolNodes
    conditional_map = {
        "lead_tools": "lead_tools",
        "lead": "lead",
        END: END,
    }

    for agent_name, (node_fn, tool_list) in registry.items():
        node_key = agent_name.lower()
        tools_key = f"{node_key}_tools"

        workflow.add_node(node_key, _make_debug_node(node_fn, node_key))
        workflow.add_node(tools_key, ToolNode(tool_list))

        # Inner ReAct loop for this agent
        workflow.add_conditional_edges(
            node_key,
            tools_condition,
            {"tools": tools_key, END: "lead"},
        )
        workflow.add_edge(tools_key, node_key)

        conditional_map[node_key] = node_key

    # 4. Entry point → Lead
    workflow.add_edge(START, "lead")
    workflow.add_conditional_edges("lead", _make_lead_router(registry), conditional_map)

    # 5. Checkpointing
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory, interrupt_before=["lead"])

    return app


def run_workflow_and_save_artifacts(app, initial_state: dict, thread_id: str = "mad-1"):
    """Runs the graph and writes all generated artifacts to disk."""
    config = {"configurable": {"thread_id": thread_id}}
    
    # First invoke - runs until interrupt before Lead node
    print(f"[Workflow] Step 1: Initial invoke (pauses at interrupt)...")
    state1 = app.invoke(initial_state, config=config)
    print(f"[Workflow]   Messages after step 1: {len(state1.get('messages', []))}")
    
    # Resume execution to continue past the interrupt
    # This allows the Lead orchestrator and Requirements agent to actually execute
    print(f"[Workflow] Step 2: Resume invoke (executes Lead + Requirements)...")
    try:
        state2 = app.invoke(None, config=config)
        print(f"[Workflow]   Messages after step 2: {len(state2.get('messages', []))}")
    except Exception as e:
        # Graph may complete or error - either way, get final state from checkpoint
        print(f"[Workflow]   Resume error: {type(e).__name__}: {str(e)[:100]}")
    
    print(f"[Workflow] Step 3: Retrieving final state...")
    final_state = app.get_state(config).values
    print(f"[Workflow]   Final artifacts: {list(final_state.get('artifacts', {}).keys())}")
    print(f"[Workflow]   Final macro_phase: {final_state.get('macro_phase')}")
    
    # Save any artifacts that were generated
    saved_count = 0
    for filename, content in (final_state.get("artifacts") or {}).items():
        with open(os.path.join(os.getcwd(), filename), "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[Workflow] Saved: {filename}")
        saved_count += 1
    
    if saved_count == 0:
        print(f"[Workflow] No artifacts generated")


if __name__ == "__main__":
    app = build_ecosystem_graph()
    app.get_graph().print_ascii()
