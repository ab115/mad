#!/usr/bin/env python
"""
Debug the actual LLM responses to see what's being generated.
"""
import os
import sys
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))

from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState
from langchain_core.messages import HumanMessage

load_dotenv()

def main():
    print("[Setup] Building ecosystem graph...")
    app = build_ecosystem_graph()
    
    print("[Setup] Creating initial state...")
    initial_state: AgentState = {
        "messages": [
            HumanMessage(content="Generate a requirements.md file. Wrap your response in <draft_requirements>...</draft_requirements> tags.")
        ],
        "artifacts": {},
        "macro_phase": "Requirements",
        "active_agent": None,
        "clarification_requested": None,
        "user_clarification_response": None,
        "repository_path": os.getcwd(),
    }
    
    config = {"configurable": {"thread_id": "debug-messages"}}
    
    print("\n[Step 1] Initial invoke (pauses at interrupt)...")
    state1 = app.invoke(initial_state, config=config)
    print(f"  Messages: {len(state1.get('messages', []))}")
    
    print("\n[Step 2] Resume invoke (executes Lead + Requirements)...")
    try:
        state2 = app.invoke(None, config=config)
    except Exception as e:
        print(f"  Error (continuing anyway): {type(e).__name__}")
        state2 = None
    
    print("\n[Step 3] Get final state...")
    final_state = app.get_state(config).values
    
    print(f"\n[Messages] Total: {len(final_state.get('messages', []))}")
    for i, msg in enumerate(final_state.get("messages", [])):
        sender = msg.__class__.__name__
        content = msg.content if hasattr(msg, 'content') else str(msg)
        content_preview = content[:150] + "..." if len(content) > 150 else content
        print(f"\n  [{i}] {sender}:")
        print(f"      {content_preview}")
        
        # Check for draft_requirements tags
        if "<draft_requirements>" in content:
            print(f"      [FOUND DRAFT_REQUIREMENTS TAG]")
        
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"      Tool calls: {[tc.name for tc in msg.tool_calls]}")
    
    print(f"\n[Artifacts] {list(final_state.get('artifacts', {}).keys())}")
    print(f"[Phase] {final_state.get('macro_phase')}")

if __name__ == "__main__":
    main()
        "repository_path": os.getcwd(),
    }
    
    config = {"configurable": {"thread_id": "debug-1"}}
    
    print("\n[Step 1] Initial invoke...")
    state1 = app.invoke(initial_state, config=config)
    print(f"  Messages: {len(state1.get('messages', []))}")
    
    print("\n[Step 2] Resume...")
    try:
        state2 = app.invoke(None, config=config)
        print(f"  Messages: {len(state2.get('messages', []))}")
    except Exception as e:
        print(f"  Error during resume: {type(e).__name__}")
        # Get state from checkpoint anyway
        state2 = app.get_state(config).values
        print(f"  Messages from checkpoint: {len(state2.get('messages', []))}")
    print(f"  Artifacts: {list(state2.get('artifacts', {}).keys())}")
    
    # Show ALL messages to see what's being generated
    print("\n[Messages in final state]:")
    for i, msg in enumerate(state2.get("messages", [])):
        print(f"\nMessage {i}: {msg.__class__.__name__}")
        if hasattr(msg, 'content'):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            # Show first 500 chars
            preview = content[:500] if len(content) > 500 else content
            print(f"  {preview}")
            
            # Check for draft_requirements
            if "<draft_requirements>" in content:
                print("  [FOUND] <draft_requirements> tag!")
                draft = content.split("<draft_requirements>")[1].split("</draft_requirements>")[0]
                print(f"  Draft length: {len(draft)} chars")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  Tool calls: {[tc.name for tc in msg.tool_calls]}")

if __name__ == "__main__":
    main()
