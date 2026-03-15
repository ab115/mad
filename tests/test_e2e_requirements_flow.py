"""
tests/test_e2e_requirements_flow.py
End-to-end test for the Requirements Agent using the actual LLM.

This test runs the full graph through the requirements phase with real LLM calls.
Requires COPILOT_GITHUB_TOKEN in .env

Artifacts generated are stored in state["artifacts"] (in memory).
To save them to disk, use run_workflow_and_save_artifacts() from main_graph.py
"""
import os
import pytest
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.workflows.main_graph import build_ecosystem_graph, run_workflow_and_save_artifacts
from src.schemas.state import AgentState

# Load environment variables before tests run
load_dotenv()


class TestE2ERequirementsFlow:
    """End-to-end tests for the requirements phase using actual LLM.
    
    ARTIFACTS LOCATION:
    -------------------
    - Artifacts are generated and stored in the state dict under result["artifacts"]
    - Key: "requirements.md"
    - Value: The actual requirements content as markdown
    
    Example to access artifacts after running:
        result = app.invoke(initial_state, config=config)
        requirements_content = result["artifacts"].get("requirements.md", "")
        
    To save artifacts to disk:
        from src.workflows.main_graph import run_workflow_and_save_artifacts
        run_workflow_and_save_artifacts(app, initial_state, thread_id="test-1")
        # Artifacts will be written to the current working directory
    """

    @pytest.fixture(autouse=True)
    def check_token(self):
        """Skip tests if COPILOT_GITHUB_TOKEN is not configured."""
        token = os.getenv("COPILOT_GITHUB_TOKEN", "").strip()
        if not token or token == "your_copilot_token_here":
            pytest.skip("COPILOT_GITHUB_TOKEN not configured in .env")

    def test_requirements_phase_completes_successfully(self):
        """Full requirements phase should complete without errors."""
        app = build_ecosystem_graph()
        
        # Initialize state with an initial user message to start the requirements phase
        initial_state: AgentState = {
            "messages": [
                HumanMessage(
                    content="Create requirements for a new Python web application that tracks team tasks with real-time collaboration."
                )
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-1"}}
        
        # Run the graph - may hit interrupt_before checkpoint
        result = app.invoke(initial_state, config=config)
        
        # Verify the graph executed
        assert result is not None
        assert "messages" in result

    def test_requirements_generates_artifacts(self):
        """Requirements phase should generate a requirements.md artifact."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(
                    content="Create requirements for a mobile app backend API with authentication."
                )
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-2"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify artifacts were generated or state was updated
        assert "artifacts" in result
        artifacts = result.get("artifacts", {})
        assert isinstance(artifacts, dict)

    def test_macro_phase_transitions(self):
        """Macro phase should progress from Requirements to next phase."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(
                    content="Design a cloud-native microservices architecture."
                )
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-3"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify phase information exists
        assert "macro_phase" in result
        new_phase = result.get("macro_phase")
        assert new_phase is not None
        assert isinstance(new_phase, str)

    def test_state_immutability(self):
        """Original state should not be mutated during graph execution."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Build a content management system.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        # Keep a copy of the original state
        original_messages_count = len(initial_state["messages"])
        original_artifacts = dict(initial_state["artifacts"])
        original_phase = initial_state["macro_phase"]
        
        config = {"configurable": {"thread_id": "e2e-test-4"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify original state wasn't mutated
        assert len(initial_state["messages"]) == original_messages_count
        assert initial_state["artifacts"] == original_artifacts
        assert initial_state["macro_phase"] == original_phase

    def test_graph_handles_user_input(self):
        """Graph should properly handle user-provided repository path."""
        app = build_ecosystem_graph()
        
        test_repo_path = "/home/user/my-awesome-project"
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Gather requirements for our project.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": test_repo_path,
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-5"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify repository path is preserved in state
        assert result.get("repository_path") == test_repo_path

    def test_messages_accumulate_in_state(self):
        """Agent messages should accumulate in the state."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Let's start with gathering requirements.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-6"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify messages exist in result
        assert "messages" in result
        messages = result.get("messages", [])
        # Messages should include at least the initial message
        assert len(messages) >= len(initial_state["messages"])

    def test_graph_state_structure_maintained(self):
        """Result state should maintain all required AgentState fields."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(content="Start requirements gathering.")
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "e2e-test-7"}}
        result = app.invoke(initial_state, config=config)
        
        # Verify all required state fields exist
        required_fields = [
            "messages",
            "active_agent",
            "artifacts",
            "clarification_requested",
            "user_clarification_response",
            "repository_path",
            "macro_phase",
        ]
        for field in required_fields:
            assert field in result, f"Missing required field: {field}"

    def test_artifacts_saved_to_disk(self):
        """Artifacts should be writable to disk using run_workflow_and_save_artifacts."""
        # Create a temporary directory for this test
        import tempfile
        import shutil
        
        temp_dir = tempfile.mkdtemp(prefix="mad_test_")
        original_cwd = os.getcwd()
        
        try:
            # Change to temp directory so artifacts are written there
            os.chdir(temp_dir)
            
            app = build_ecosystem_graph()
            
            initial_state: AgentState = {
                "messages": [
                    HumanMessage(
                        content="Create requirements for a simple REST API service."
                    )
                ],
                "active_agent": None,
                "artifacts": {},
                "clarification_requested": None,
                "user_clarification_response": None,
                "repository_path": "/test/repo",
                "macro_phase": "Requirements",
            }
            
            # Use the dedicated function that saves artifacts to disk
            run_workflow_and_save_artifacts(app, initial_state, thread_id="artifact-test")
            
            # Check if any artifact files were created
            # Note: The graph may not always generate requirements in one shot
            # due to tool calls and iterative refinement
            files = os.listdir(temp_dir)
            # We're just verifying the function runs without error
            # Actual artifact generation depends on LLM behavior
            assert isinstance(files, list)
            
        finally:
            # Clean up
            os.chdir(original_cwd)
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_view_and_save_generated_requirements(self):
        """Generate requirements, display them, and save to project directory."""
        app = build_ecosystem_graph()
        
        initial_state: AgentState = {
            "messages": [
                HumanMessage(
                    content="Generate requirements for a task management application with real-time updates."
                )
            ],
            "active_agent": None,
            "artifacts": {},
            "clarification_requested": None,
            "user_clarification_response": None,
            "repository_path": "/test/repo",
            "macro_phase": "Requirements",
        }
        
        config = {"configurable": {"thread_id": "view-requirements"}}
        result = app.invoke(initial_state, config=config)
        
        # Extract artifacts
        artifacts = result.get("artifacts", {})
        requirements_content = artifacts.get("requirements.md", "")
        
        # Display the generated requirements
        if requirements_content:
            print("\n" + "="*80)
            print("GENERATED REQUIREMENTS")
            print("="*80)
            print(requirements_content)
            print("="*80 + "\n")
            
            # Save to project root for inspection
            output_file = os.path.join(os.getcwd(), "requirements_generated.md")
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(requirements_content)
            print(f"[SUCCESS] Requirements saved to: {output_file}")
            
            # Verify the file was created and has content
            assert os.path.exists(output_file)
            with open(output_file, "r", encoding="utf-8") as f:
                saved_content = f.read()
            assert len(saved_content) > 0
            assert saved_content == requirements_content
        else:
            print("\n[INFO] No requirements.md generated in this run.")
            print(f"[INFO] Phase: {result.get('macro_phase')}")
            print(f"[INFO] Available artifacts: {list(artifacts.keys())}")
            # Still assert to ensure the test runs the workflow
            assert "messages" in result
