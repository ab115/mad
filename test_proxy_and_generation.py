#!/usr/bin/env python
"""
Direct test of requirements generation with real LLM via proxy.
Shows LLM responses so we can debug what's being generated.
"""
import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Add src to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState

load_dotenv()

def test_full_flow_with_debug():
    """Test the full flow with detailed debugging output."""
    print("[Start] Building ecosystem graph...")
    app = build_ecosystem_graph()
    
    print("[Setup] Creating initial state...")
    initial_state: AgentState = {
        "messages": [
            HumanMessage(content=(
                "Analyze the codebase at the current directory and generate a comprehensive requirements.md file. "
                "Include system requirements, dependencies, configuration, and architecture overview. "
                "Wrap your final requirements in <draft_requirements>...</draft_requirements> tags."
            ))
        ],
        "artifacts": {},
        "macro_phase": "Requirements",
        "active_agent": None,
        "clarification_requested": None,
        "user_clarification_response": None,
        "repository_path": os.getcwd(),
    }
    
    print("[Flow] Starting workflow with checkpoint/resume...")
    config = {"configurable": {"thread_id": "test-debug-1"}}
    
    # Step 1: Initial invoke - should pause at interrupt before lead
    print("\n[Step 1] First invoke (pauses at interrupt before Lead)...")
    try:
        state1 = app.invoke(initial_state, config=config)
        print(f"  [OK] Paused at interrupt")
        print(f"  Messages count: {len(state1.get('messages', []))}")
        print(f"  Artifacts: {list(state1.get('artifacts', {}).keys())}")
    except Exception as e:
        print(f"  [ERROR] {e}")
        return
    
    # Step 2: Resume - executes Lead orchestrator and delegates
    print("\n[Step 2] Resume invoke (runs Lead -> Requirements Agent)...")
    try:
        state2 = app.invoke(None, config=config)
        print(f"  [OK] Resumed successfully")
        print(f"  Messages count: {len(state2.get('messages', []))}")
        print(f"  Artifacts: {list(state2.get('artifacts', {}).keys())}")
        
        # Show last message (should be from Requirements Agent or Lead)
        if state2.get("messages"):
            last_msg = state2["messages"][-1]
            print(f"\n[LastMessage] Role: {last_msg.__class__.__name__}")
            content_preview = last_msg.content[:200] if hasattr(last_msg, 'content') else str(last_msg)[:200]
            print(f"  Content preview: {content_preview}...")
            
            # Check if requirements.md was generated
            if "requirements.md" in state2.get("artifacts", {}):
                print(f"\n[SUCCESS] requirements.md generated!")
                print(f"  Size: {len(state2['artifacts']['requirements.md'])} chars")
                
                # Save it
                with open("requirements.md", "w", encoding="utf-8") as f:
                    f.write(state2['artifacts']['requirements.md'])
                print(f"  Saved to: requirements.md")
            else:
                print(f"\n[INFO] No requirements.md in artifacts yet")
                print(f"  Macro phase: {state2.get('macro_phase')}")
                
                # If there are messages, show what the LLM is saying
                if state2.get("messages"):
                    for i, msg in enumerate(state2["messages"][-3:]):  # Last 3 messages
                        print(f"\n  Message {i}:")
                        if hasattr(msg, 'content'):
                            print(f"    {msg.content[:300]}...")
                        if hasattr(msg, 'tool_calls'):
                            print(f"    Tool calls: {[tc.name for tc in msg.tool_calls]}")
    
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[Complete] Test finished")


if __name__ == "__main__":
    test_full_flow_with_debug()
