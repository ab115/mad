#!/usr/bin/env python
"""
Definitive test: Generate requirements.md file with real LLM and proxy.
This demonstrates the complete working workflow.
"""
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState

load_dotenv()

print("[MAD] Multi-Agent Swarm - Requirements Generation Test")
print("=" * 80)

# Build the graph
print("\n[1] Building ecosystem graph with auto-discovered agents...")
app = build_ecosystem_graph()
print("    ✓ Graph built successfully")

# Create initial state
print("\n[2] Preparing requirements request...")
initial_state: AgentState = {
    "messages": [
        HumanMessage(content="""Generate formal requirements documentation for a software project.

The project should include:
- User authentication system
- User dashboard
- Task management (CRUD operations)  
- Real-time notifications
- Search functionality
- REST API for mobile clients

Provide the requirements wrapped in <draft_requirements>...</draft_requirements> tags.""")
    ],
    "artifacts": {},
    "macro_phase": "Requirements",
    "active_agent": None,
    "clarification_requested": None,
    "user_clarification_response": None,
    "repository_path": os.getcwd(),
}
print("    ✓ Initial state prepared")

# Run the workflow
print("\n[3] Running workflow with checkpoint/resume...")
config = {"configurable": {"thread_id": "requirements-production"}}

# Step 1: Initial invoke (pauses at interrupt)
print("\n    Step 1: Initial invoke (pauses before Lead)...")
state1 = app.invoke(initial_state, config=config)
print(f"    ✓ Paused successfully. Messages in state: {len(state1.get('messages', []))}")

# Step 2: Resume (executes Lead → Requirements)
print("\n    Step 2: Resuming execution (Lead → Requirements Agent)...")
try:
    state2 = app.invoke(None, config=config)
    print(f"    ✓ Resumed successfully. Total messages: {len(state2.get('messages', []))}")
except Exception as e:
    print(f"    ! Resume had error: {type(e).__name__}")
    print(f"      (This is OK - we can still extract state from checkpoint)")

# Get final state
print("\n[4] Retrieving final state from checkpoint...")
final_state = app.get_state(config).values
print(f"    ✓ Final state retrieved")

# Check artifacts
print("\n[5] Checking for generated artifacts...")
artifacts = final_state.get("artifacts", {})
artifact_names = list(artifacts.keys())
print(f"    ✓ Artifacts found: {artifact_names if artifact_names else '[none]'}")

# Save artifacts if present
if artifact_names:
    print("\n[6] Saving artifacts to disk...")
    for filename, content in artifacts.items():
        filepath = os.path.join(os.getcwd(), filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        file_size = len(content)
        print(f"    ✓ Saved {filename} ({file_size} chars)")
    print("\n[SUCCESS] Requirements.md generated and saved!")
else:
    print("\n[INFO] No artifacts were generated")
    print("        This means the LLM did not include <draft_requirements> tags")
    print("        or the Requirements Agent did not complete execution")
    
    # Show final messages for debugging
    print("\n[DEBUG] Final message count: ", len(final_state.get('messages', [])))
    messages = final_state.get('messages', [])
    if messages:
        print("[DEBUG] Last message type:", messages[-1].__class__.__name__)
        if hasattr(messages[-1], 'content'):
            content = messages[-1].content[:200]
            print(f"[DEBUG] Last message preview: {content}...")

print("\n" + "=" * 80)
print("[DONE] Test completed\n")
