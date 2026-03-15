#!/usr/bin/env python
"""
Example: Generate and save requirements.md using the MAD Swarm

This script demonstrates how to:
1. Initialize the ecosystem graph
2. Start the requirements phase
3. Access generated artifacts from the state
4. Save them to disk

Run this to generate a real requirements.md file.
"""
import sys
import traceback

try:
    import os
    from dotenv import load_dotenv
    from langchain_core.messages import HumanMessage
    from src.workflows.main_graph import build_ecosystem_graph, run_workflow_and_save_artifacts
    from src.schemas.state import AgentState
except Exception as e:
    print(f"[ERROR] Import failed: {e}")
    traceback.print_exc()
    sys.exit(1)


def main():
    # Load environment variables (COPILOT_GITHUB_TOKEN)
    load_dotenv()
    
    # Build the ecosystem graph
    print("[Setup] Building ecosystem graph...", flush=True)
    app = build_ecosystem_graph()
    print("[Setup] Graph built successfully!", flush=True)
    
    # Define the initial state with a requirements request
    print("[Setup] Creating initial state...", flush=True)
    initial_state: AgentState = {
        "messages": [
            HumanMessage(
                content="""Generate comprehensive software requirements documentation for a project with these features:
                
1. User authentication (login, signup, password reset)  
2. Dashboard showing user profile and recent activity
3. CRUD operations for tasks (create, read, update, delete)
4. Task prioritization and categorization
5. Search functionality
6. Real-time notifications

Consider performance, scalability, and security in your requirements."""
            )
        ],
        "active_agent": None,
        "artifacts": {},
        "clarification_requested": None,
        "user_clarification_response": None,
        "repository_path": os.getcwd(),
        "macro_phase": "Requirements",
    }
    print("[Setup] Initial state ready!", flush=True)
    
    # Option 1: Use the dedicated function that saves artifacts to disk
    print("[Execution] Running workflow and saving artifacts to disk...", flush=True)
    print(f"[Output] Artifacts will be saved to: {os.getcwd()}", flush=True)
    try:
        run_workflow_and_save_artifacts(app, initial_state, thread_id="requirements-gen-1")
        print("[Execution] Workflow completed!", flush=True)
    except Exception as e:
        print(f"[Execution] Error: {e}", flush=True)
        import traceback
        traceback.print_exc()
    
    # Option 2: If you want to manually access artifacts from state
    print("\n[Alternative] Manual artifact access:")
    config = {"configurable": {"thread_id": "manual-test"}}
    result = app.invoke(initial_state, config=config)
    
    artifacts = result.get("artifacts", {})
    if "requirements.md" in artifacts:
        print("[Success] Requirements generated!")
        print(f"[Preview] First 500 chars:\n{artifacts['requirements.md'][:500]}...")
        
        # Save manually if desired
        with open("requirements_manual.md", "w", encoding="utf-8") as f:
            f.write(artifacts["requirements.md"])
        print("[Saved] File written to: requirements_manual.md")
    else:
        print("[Info] No requirements.md generated in this run.")
        print(f"[Debug] Available artifacts: {list(artifacts.keys())}")
        print(f"[Debug] Macro phase: {result.get('macro_phase')}")


if __name__ == "__main__":
    main()
