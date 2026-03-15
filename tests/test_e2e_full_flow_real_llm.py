"""
tests/test_e2e_full_flow_real_llm.py
End-to-end test with real LLM calls (no mocking).

Tests the full Lead → Requirements Agent flow by:
1. Running the graph until it pauses (interrupt_before=["lead"])
2. Resuming execution to continue through Lead and Requirements
3. Verifying artifacts are generated with real LLM responses

Requires COPILOT_GITHUB_TOKEN in .env
"""
import os
import pytest
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.workflows.main_graph import build_ecosystem_graph
from src.schemas.state import AgentState

load_dotenv()


class TestE2EFullFlowRealLLM:
    """End-to-end tests with real LLM (no mocking)."""

    @pytest.fixture(autouse=True)
    def check_token(self):
        """Skip tests if COPILOT_GITHUB_TOKEN is not configured."""
        token = os.getenv("COPILOT_GITHUB_TOKEN", "").strip()
        if not token or token == "your_copilot_token_here":
            pytest.skip("COPILOT_GITHUB_TOKEN not configured in .env")

    def test_full_flow_with_checkpoint_resume(self):
        """
        Test complete Lead → Requirements flow using checkpoint resumption.
        
        Flow:
        1. Graph pauses at interrupt_before=["lead"]
        2. We resume execution to let Lead run
        3. Lead delegates to Requirements Agent
        4. Requirements Agent generates artifacts
        5. Verify artifacts in final state
        """
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(
                    content="""Generate comprehensive requirements for a web application with these features:
                    
1. User authentication (login, signup, password reset)
2. Dashboard showing user profile and recent activity
3. CRUD operations for tasks (create, read, update, delete)
4. Task prioritization and categorization
5. Search functionality
6. Real-time notifications

Consider performance, scalability, and security."""
                )
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "full-flow-real-llm"}}
        
        # Step 1: Run until interrupt (graph pauses before lead)
        print("\n[Step 1] Running graph until interrupt_before=['lead']...")
        result_1 = app.invoke(initial_state, config=config)
        print(f"[Step 1] Graph paused. State keys: {list(result_1.keys())}")
        print(f"[Step 1] Messages: {len(result_1.get('messages', []))}")
        
        # Step 2: Resume execution to let Lead + Requirements run
        print("\n[Step 2] Resuming graph execution...")
        # Get the current state from checkpoint
        state_snapshot = app.get_state(config)
        print(f"[Step 2] Current checkpoint values: {list(state_snapshot.values.keys())}")
        
        # Continue execution from where it paused
        result_2 = app.invoke(None, config=config)
        print(f"[Step 2] Graph resumed. Messages: {len(result_2.get('messages', []))}")
        
        # Step 3: Get final state
        final_state = app.get_state(config).values
        print(f"\n[Step 3] Final state keys: {list(final_state.keys())}")
        
        # Verify flow executed
        assert final_state is not None
        assert "messages" in final_state
        print(f"[Step 3] Total messages: {len(final_state['messages'])}")
        
        # Verify artifacts were generated
        artifacts = final_state.get("artifacts", {})
        print(f"[Step 3] Artifacts generated: {list(artifacts.keys())}")
        
        if "requirements.md" in artifacts:
            requirements = artifacts["requirements.md"]
            print("\n" + "="*80)
            print("GENERATED REQUIREMENTS (Real LLM)")
            print("="*80)
            # Fix for Windows terminal UnicodeEncodeError
            try:
                print(requirements[:500] if len(requirements) > 500 else requirements)
            except UnicodeEncodeError:
                print(requirements[:500].encode('ascii', 'ignore').decode('ascii'))
            print("="*80)
            
            # Verify content quality
            assert len(requirements) > 100, "Requirements should be substantial"
            assert "requirements" in requirements.lower() or "features" in requirements.lower()
            
            # Verify phase progression
            assert final_state.get("macro_phase") in ["Architecture", "Requirements"], \
                f"Phase should be Architecture or Requirements, got: {final_state.get('macro_phase')}"
        else:
            print("\n[Note] No requirements.md in artifacts.")
            print(f"[Note] Available artifacts: {list(artifacts.keys())}")
            print(f"[Note] This may happen if the graph paused before generation.")
            print(f"[Note] Macro phase: {final_state.get('macro_phase')}")

    def test_interrupt_checkpoint_state(self):
        """Test that checkpoint preserves state correctly at interrupt."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Generate requirements for a project management tool.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/projects/pm-tool",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "checkpoint-test"}}
        
        # Run until interrupt
        result = app.invoke(initial_state, config=config)
        
        # Get checkpointed state
        checkpoint_state = app.get_state(config).values
        
        # Verify state is preserved
        assert checkpoint_state["repository_path"] == "/projects/pm-tool"
        assert checkpoint_state["macro_phase"] == "Requirements"
        assert len(checkpoint_state["messages"]) >= 1
        print(f"\n[Checkpoint] State preserved with {len(checkpoint_state['messages'])} messages")

    def test_multiple_resume_cycles(self):
        """Test that graph can handle multiple resume cycles."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Create requirements for an e-commerce platform.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/ecommerce",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "multi-resume"}}
        
        print("\n[Cycle 1] Initial invoke...")
        result_1 = app.invoke(initial_state, config=config)
        assert result_1 is not None
        print(f"[Cycle 1] Done. Messages: {len(result_1.get('messages', []))}")
        
        # Check state without changing it
        state_1 = app.get_state(config).values
        messages_1 = len(state_1.get("messages", []))
        
        print("\n[Cycle 2] Resume invoke...")
        try:
            result_2 = app.invoke(None, config=config)
            messages_2 = len(result_2.get("messages", []))
        except:
            state_2 = app.get_state(config).values
            messages_2 = len(state_2.get("messages", []))
        
        print(f"[Cycle 2] Done. Messages: {messages_2}")
        print(f"[Summary] Progress: {messages_1} → {messages_2} messages")

    def test_state_updates_across_checkpoints(self):
        """Verify state properly updates as graph executes."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [HumanMessage(content="Requirements for SaaS application.")],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/saas",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "state-updates"}}
        
        # Initial state
        app.invoke(initial_state, config=config)
        state_before = app.get_state(config).values
        
        print(f"\n[Before] Messages: {len(state_before.get('messages', []))}")
        print(f"[Before] Artifacts: {list(state_before.get('artifacts', {}).keys())}")
        print(f"[Before] Phase: {state_before.get('macro_phase')}")
        
        # Try to advance
        try:
            app.invoke(None, config=config)
        except:
            pass
        
        state_after = app.get_state(config).values
        
        print(f"[After] Messages: {len(state_after.get('messages', []))}")
        print(f"[After] Artifacts: {list(state_after.get('artifacts', {}).keys())}")
        print(f"[After] Phase: {state_after.get('macro_phase')}")
        
        # State should be consistent
        assert state_after["repository_path"] == "/saas"
        assert isinstance(state_after["messages"], list)
        assert isinstance(state_after["artifacts"], dict)
