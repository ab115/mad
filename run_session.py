"""
run_session.py — Launch a MAD Swarm session from the command line.

Usage:
    python run_session.py "Build a REST API for user management"
    python run_session.py "Build a REST API ..." --thread my-session-1
    python run_session.py --resume my-session-1

The session events will stream live to the Debug Console at http://127.0.0.1:8000/debug
"""
import argparse
import sys
import uuid
from langchain_core.messages import HumanMessage

from src.workflows.main_graph import build_ecosystem_graph


def main():
    parser = argparse.ArgumentParser(description="Run a MAD Swarm session")
    parser.add_argument("goal", nargs="?", help="The user's goal / project description")
    parser.add_argument("--thread", default=None, help="Thread ID (default: random UUID)")
    parser.add_argument("--resume", default=None, metavar="THREAD_ID",
                        help="Resume an interrupted session by thread ID")
    args = parser.parse_args()

    app = build_ecosystem_graph()

    # -- Resume mode ----------------------------------------------------------
    if args.resume:
        thread_id = args.resume
        config = {"configurable": {"thread_id": thread_id}}
        print(f"\n[Session] Resuming thread: {thread_id}")
        print("[Session] Type your clarification (or press Enter to just approve): ", end="")
        clarification = input().strip()

        resume_state = None
        if clarification:
            resume_state = {"user_clarification_response": clarification}

        print("[Session] Resuming graph execution...\n")
        for event in app.stream(resume_state, config=config, stream_mode="updates"):
            for node, updates in event.items():
                if not isinstance(updates, dict):
                    continue
                msgs = updates.get("messages", [])
                if msgs:
                    last = msgs[-1]
                    content = getattr(last, "content", "")
                    tool_calls = getattr(last, "tool_calls", [])
                    if content:
                        print(f"[{node.upper()}] {content[:300]}")
                    for tc in (tool_calls or []):
                        print(f"  -> {tc['name']}({tc['args']})")
                artifacts = updates.get("artifacts", {})
                for name, content in artifacts.items():
                    print(f"\n[ARTIFACT GENERATED] {name} ({len(content)} chars)")
                    print("-" * 60)
                    print(content[:500] + ("..." if len(content) > 500 else ""))
                    print("-" * 60)
        return

    # -- New session mode ------------------------------------------------------
    if not args.goal:
        print("Error: provide a goal or use --resume THREAD_ID")
        parser.print_help()
        sys.exit(1)

    thread_id = args.thread or str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'='*60}")
    print(f"  MAD Swarm Session")
    print(f"  Thread ID : {thread_id}")
    print(f"  Goal      : {args.goal}")
    print(f"  Debug UI  : http://127.0.0.1:8000/debug")
    print(f"{'='*60}\n")

    initial_state = {
        "messages": [HumanMessage(content=args.goal)],
        "thread_id": thread_id,
        "macro_phase": "Requirements",
        "active_agent": None,
        "artifacts": {},
        "clarification_requested": None,
        "user_clarification_response": None,
        "repository_path": None,
    }

    # Step 1: run until interrupt (before Lead node)
    print("[Session] Step 1 - Initialising graph (pauses at interrupt)...")
    app.invoke(initial_state, config=config)
    print(f"[Session] Graph paused. Open the Debug Console to approve and resume.")
    print(f"          http://127.0.0.1:8000/debug\n")
    print(f"[Session] Or resume from terminal:")
    print(f"          python run_session.py --resume {thread_id}\n")

    print("[Session] Press Enter here to approve and resume automatically, or Ctrl+C to keep it paused: ", end="")
    try:
        input()
    except KeyboardInterrupt:
        print("\n[Session] Session left in paused state. Resume it with:")
        print(f"          python run_session.py --resume {thread_id}")
        return

    # Step 2: loop until complete
    print("[Session] Step 2 - Resuming (Lead -> Requirements)...\n")
    while True:
        state = app.get_state(config)
        if not state.next:
            break
            
        # If it's paused and the agent explicitly requested clarification, ask the user
        if state.values.get("clarification_requested"):
            print(f"\n⏸ [Session] PAUSED: Agent requested clarification:")
            print(f"  {state.values.get('clarification_requested')}")
            print("\nType your response (or press Enter to ignore): ", end="")
            try:
                clarification = input().strip()
            except KeyboardInterrupt:
                print("\n[Session] Left in paused state.")
                return
            resume_state = {"user_clarification_response": clarification} if clarification else None
        else:
            # Auto-resume routine internal breaks (e.g. interrupt_before=["lead"])
            resume_state = None

        for event in app.stream(resume_state, config=config, stream_mode="updates"):
            for node, updates in event.items():
                if not isinstance(updates, dict):
                    continue
                msgs = updates.get("messages", [])
                if msgs:
                    last = msgs[-1]
                    content = getattr(last, "content", "")
                    tool_calls = getattr(last, "tool_calls", [])
                    if content:
                        print(f"[{node.upper()}] {content[:400]}")
                    for tc in (tool_calls or []):
                        print(f"  -> {tc['name']}({list(tc['args'].keys())})")
                artifacts = updates.get("artifacts", {})
                for name, content in artifacts.items():
                    print(f"\n✅ [ARTIFACT GENERATED] {name} ({len(content)} chars)")
                    print("-" * 60)
                    print(content[:600] + ("..." if len(content) > 600 else ""))
                    print("-" * 60)

    print(f"\n[Session] Done. Thread ID: {thread_id}")
    print(f"[Session] View full results in the Debug Console: http://127.0.0.1:8000/debug")


if __name__ == "__main__":
    main()
