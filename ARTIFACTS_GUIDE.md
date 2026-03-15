# Requirements Generation - Artifact Storage Guide

## Overview

When the Requirements Agent runs, it generates artifacts and stores them in the **state dictionary**. These artifacts are **not automatically written to disk** - they must be explicitly saved using the workflow functions.

## Where Requirements.md is Generated

### 1. **In-Memory Storage (State)**
Artifacts are stored in the LangGraph state under the key `"artifacts"`:

```python
from src.workflows.main_graph import build_ecosystem_graph
from langchain_core.messages import HumanMessage

app = build_ecosystem_graph()

initial_state = {
    "messages": [HumanMessage(content="Create requirements for...")],
    "artifacts": {},  # ← Artifacts start empty
    # ... other state fields
}

config = {"configurable": {"thread_id": "my-run"}}
result = app.invoke(initial_state, config=config)

# Access the generated requirements from state
requirements_content = result["artifacts"].get("requirements.md", "")
print(requirements_content)
```

### 2. **Source Code Location**
The Requirements Agent extracts the `<draft_requirements>` tag from the LLM response and stores it in `src/agents/requirements.py` (lines 123):

```python
if "<draft_requirements>" in response.content and not response.tool_calls:
    draft = (
        response.content
        .split("<draft_requirements>")[1]
        .split("</draft_requirements>")[0]
        .strip()
    )
    artifacts = dict(state.get("artifacts") or {})
    artifacts["requirements.md"] = draft  # ← Stored in state
    updates["artifacts"] = artifacts
    updates["macro_phase"] = "Architecture"
```

## Saving to Disk

### Option A: Using `run_workflow_and_save_artifacts()`

This function handles the complete flow and saves artifacts to disk:

```python
from src.workflows.main_graph import build_ecosystem_graph, run_workflow_and_save_artifacts
from langchain_core.messages import HumanMessage
import os

app = build_ecosystem_graph()

initial_state = {
    "messages": [HumanMessage(content="Generate requirements...")],
    "artifacts": {},
    "macro_phase": "Requirements",
    # ... other fields
}

# This will save requirements.md to the current working directory
run_workflow_and_save_artifacts(app, initial_state, thread_id="my-run")
# → Creates: requirements.md (in current directory)
```

**How it works** (from `src/workflows/main_graph.py`):
```python
def run_workflow_and_save_artifacts(app, initial_state: dict, thread_id: str = "mad-1"):
    """Runs the graph and writes all generated artifacts to disk."""
    config = {"configurable": {"thread_id": thread_id}}
    app.invoke(initial_state, config=config)
    final_state = app.get_state(config).values
    for filename, content in (final_state.get("artifacts") or {}).items():
        with open(os.path.join(os.getcwd(), filename), "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[Workflow] Saved: {filename}")
```

### Option B: Manual Artifact Access & Save

Access artifacts from the result state and save them yourself:

```python
app = build_ecosystem_graph()
config = {"configurable": {"thread_id": "my-run"}}
result = app.invoke(initial_state, config=config)

# Get artifacts from state
artifacts = result.get("artifacts", {})

# Save manually
if "requirements.md" in artifacts:
    with open("requirements.md", "w", encoding="utf-8") as f:
        f.write(artifacts["requirements.md"])
    print("Saved: requirements.md")
```

## Understanding Graph Execution

The graph has an **interrupt point** at the Lead Orchestrator:

```python
workflow.compile(checkpointer=memory, interrupt_before=["lead"])
```

This means:
- The graph may pause at the Lead node
- You may need to call `.invoke()` multiple times to complete the full flow
- Artifacts are accumulated in state as the graph progresses

## Testing Artifacts

The end-to-end tests verify artifact generation:

```bash
# Run all E2E tests that verify artifacts
pytest tests/test_e2e_requirements_flow.py -v

# Specific test for artifact saving
pytest tests/test_e2e_requirements_flow.py::TestE2ERequirementsFlow::test_artifacts_saved_to_disk -v
```

## Example Files

- **[example_generate_requirements.py](../example_generate_requirements.py)** - Complete working example
- **[tests/test_e2e_requirements_flow.py](../tests/test_e2e_requirements_flow.py)** - E2E tests showing artifact handling

## Common Issues

### Issue: Artifacts dictionary is empty
**Solution:** The graph may have paused due to the interrupt. You may need to:
1. Check if the graph has reached the interrupt point
2. Resume execution if necessary
3. The LLM must output text within `<draft_requirements>...</draft_requirements>` tags

### Issue: requirements.md file not created
**Solution:** 
1. Verify `run_workflow_and_save_artifacts()` was called
2. Check your current working directory: `os.getcwd()`
3. Verify the LLM generated the requirements (check result["artifacts"])
4. Manually save the artifacts if needed

## Summary

| Method | Where Stored | How to Access | How to Save |
|--------|-------------|---------------|------------|
| State Dict | In-memory | `result["artifacts"]["requirements.md"]` | Manual file write |
| Auto-save | Disk (cwd) | Read from file | Use `run_workflow_and_save_artifacts()` |

The workflow generates artifacts in-memory first, then you choose how to persist them.
