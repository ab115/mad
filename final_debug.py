#!/usr/bin/env python
"""Show all message contents to debug why artifacts aren't being generated."""
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState

load_dotenv()

app = build_ecosystem_graph()

initial_state: AgentState = {
    "messages": [
        HumanMessage(
            content="""Generate comprehensive software requirements documentation for a project with these features:
            
1. User authentication
2. Dashboard
3. CRUD operations for tasks
4. Search functionality

Consider performance, scalability, and security."""
        )
    ],
    "artifacts": {},
    "macro_phase": "Requirements",
    "active_agent": None,
    "clarification_requested": None,
    "user_clarification_response": None,
    "repository_path": os.getcwd(),
}

config = {"configurable": {"thread_id": "final-debug"}}

print("[Step 1] Initial invoke...\n")
state1 = app.invoke(initial_state, config=config)

print("[Step 2] Resume invoke...\n")
try:
    state2 = app.invoke(None, config=config)
except Exception as e:
    print(f"Error (continuing): {type(e).__name__}\n")

print("[Step 3] Final state messages:\n")
final_state = app.get_state(config).values
messages = final_state.get("messages", [])

for i, msg in enumerate(messages):
    print(f"\n{'='*80}")
    print(f"MESSAGE {i}: {msg.__class__.__name__}")
    print(f"{'='*80}")
    
    content = msg.content if hasattr(msg, 'content') else str(msg)
    
    # Show full content
    print(content)
    
    # Check for XML tags
    if "<draft_requirements>" in content:
        print("\n[FOUND] <draft_requirements> tags!")
        draft = content.split("<draft_requirements>")[1].split("</draft_requirements>")[0]
        print(f"Draft length: {len(draft)} chars")
    
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"\n[TOOL CALLS]: {[tc.name for tc in msg.tool_calls]}")

print(f"\n\n[SUMMARY] Artifacts: {list(final_state.get('artifacts', {}).keys())}")
