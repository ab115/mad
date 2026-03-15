"""
graph_callbacks.py — Debug instrumentation callbacks for LangGraph.
Publishes structured events to the debug event bus so the UI can display them.
"""
from src.debug.event_bus import publish
from src.proxy import gateway as gw


def on_node_start(node_name: str, thread_id: str, state: dict) -> None:
    """Called before each graph node executes."""
    publish("agent_start", {
        "node": node_name,
        "thread_id": thread_id,
        "active_agent": state.get("active_agent"),
        "macro_phase": state.get("macro_phase"),
    })
    gw.update_session_state(thread_id, state)


def on_node_end(node_name: str, thread_id: str, state: dict, updates: dict) -> None:
    """Called after each graph node completes."""
    # Extract any tool calls from the latest AI message
    tool_calls = []
    last_message = ""
    messages = updates.get("messages", [])
    if messages:
        last = messages[-1]
        last_message = getattr(last, "content", "")
        if hasattr(last, "tool_calls") and last.tool_calls:
            tool_calls = [{"name": tc["name"], "args": tc["args"]} for tc in last.tool_calls]

    publish("agent_end", {
        "node": node_name,
        "thread_id": thread_id,
        "tool_calls": tool_calls,
        "last_message": last_message,
    })

    # If artifacts changed, emit a separate artifact_updated event
    new_artifacts = updates.get("artifacts", {})
    old_artifacts = state.get("artifacts") or {}
    for name, content in new_artifacts.items():
        if name not in old_artifacts or old_artifacts[name] != content:
            publish("artifact_updated", {
                "thread_id": thread_id,
                "artifact_name": name,
                "char_count": len(content or ""),
            })

    # Merge updates into state for the session store
    merged = {**state, **updates}
    gw.update_session_state(thread_id, merged)
    publish("state_updated", {"thread_id": thread_id})
