---
name: RequirementsAgent
description: Analyzes codebases and user input to generate a formal 'requirements.md'. Must be the first agent executed.
module: src.agents.requirements
node: requirements_agent_node
tools: ENVIRONMENT_TOOLS
---

## Overview
This is a dedicated sub-agent in the Swarm responsible for requirements gathering.

## Instructions
1. Delegate to this agent when the `macro_phase` is 'Requirements'.
2. Provide it with clear instructions to formulate the project requirements.
3. Once it outputs `requirements.md`, you can transition the macro_phase to 'Architecture'.
