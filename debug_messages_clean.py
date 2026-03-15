#!/usr/bin/env python
"""Debug script to see actual LLM responses and why artifacts aren't generated."""
import os
from dotenv import load_dotenv

# Force reload config BEFORE importing anything else
load_dotenv()

# Clear any cached imports
import sys
for mod in list(sys.modules.keys()):
    if 'config' in mod or 'llm' in mod or 'workflows' in mod:
        del sys.modules[mod]

from langchain_core.messages import HumanMessage
from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState

print("[Setup] Building ecosystem graph...")
app = build_ecosystem_graph()

print("[Setup] Creating initial state...")
initial_state: AgentState = {
    "messages": [
        HumanMessage(content="Generate requirements.md. Wrap response in <draft_requirements>...</draft_requirements> tags.")
    ],
    "artifacts": {},
    "macro_phase": "Requirements",
    "active_agent": None,
    "clarification_requested": None,
    "user_clarification_response": None,
    "repository_path": os.getcwd(),
}

config = {"configurable": {"thread_id": "debug-2"}}

print("\n[Step 1] Initial invoke (pauses at interrupt)...")
state1 = app.invoke(initial_state, config=config)
print(f"  Messages: {len(state1.get('messages', []))}")

print("\n[Step 2] Resume invoke...")
try:
    state2 = app.invoke(None, config=config)
    print(f"  Messages: {len(state2.get('messages', []))}")
except Exception as e:
    print(f"  Error during resume: {type(e).__name__}: {str(e)[:100]}")

print("\n[Step 3] Getting final state from checkpoint...")
final_state = app.get_state(config).values
print(f"  Total messages: {len(final_state.get('messages', []))}")
print(f"  Artifacts: {list(final_state.get('artifacts', {}).keys())}")

print("\n[All Messages in final state]:")
for i, msg in enumerate(final_state.get("messages", [])):
    print(f"\n--- Message {i}: {msg.__class__.__name__} ---")
    if hasattr(msg, 'content'):
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        preview = content[:300] if len(content) > 300 else content
        print(f"{preview}")
        
        if "<draft_requirements>" in content:
            print("\n[FOUND] <draft_requirements> tag!")
            draft = content.split("<draft_requirements>")[1].split("</draft_requirements>")[0].strip()
            print(f"Draft length: {len(draft)} chars")
            print(f"Preview: {draft[:200]}...")
    
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"Tool calls: {[tc.name for tc in msg.tool_calls]}")
