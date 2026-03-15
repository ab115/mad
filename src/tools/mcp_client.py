"""
GitHub MCP Client — P1 Fix
Spawns the standard npx @modelcontextprotocol/server-github via stdio,
enumerates available tools, and wraps them as LangChain @tool callables.
"""
import os
import asyncio
from typing import List, Any
from langchain_core.tools import tool, StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def get_github_mcp_command() -> list[str]:
    """Returns the npx command to spawn the GitHub MCP server."""
    github_pat = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN") or os.getenv("COPILOT_GITHUB_TOKEN")
    if not github_pat:
        raise ValueError(
            "GITHUB_PERSONAL_ACCESS_TOKEN or COPILOT_GITHUB_TOKEN is required in .env "
            "to run the GitHub MCP server."
        )
    return ["npx", "-y", "@modelcontextprotocol/server-github"]


def _mcp_tool_to_langchain(session: ClientSession, tool_def: Any) -> StructuredTool:
    """
    Wraps a single MCP tool definition as a LangChain StructuredTool.
    The wrapper calls `session.call_tool()` at execution time.
    """
    tool_name = tool_def.name
    tool_description = tool_def.description or f"GitHub MCP tool: {tool_name}"

    # Build the synchronous callable that LangChain will invoke
    def _call_tool(**kwargs) -> str:
        """Synchronous wrapper around the async MCP tool call."""
        async def _async_call():
            result = await session.call_tool(tool_name, arguments=kwargs)
            # MCP returns a list of content objects; join text content
            return "\n".join(
                c.text for c in result.content if hasattr(c, "text")
            )
        return asyncio.run(_async_call())

    _call_tool.__name__ = tool_name
    _call_tool.__doc__ = tool_description

    return StructuredTool.from_function(
        func=_call_tool,
        name=tool_name,
        description=tool_description,
    )


def get_github_mcp_tools() -> List[StructuredTool]:
    """
    Spawns the GitHub MCP npx server, lists all available tools,
    and returns them as LangChain StructuredTools.

    Called once at agent startup (when ENVIRONMENT_TOOLS is built).
    """
    command = get_github_mcp_command()
    pat = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN") or os.getenv("COPILOT_GITHUB_TOKEN")
    env = {**os.environ, "GITHUB_PERSONAL_ACCESS_TOKEN": pat or ""}

    server_params = StdioServerParameters(
        command=command[0],
        args=command[1:],
        env=env
    )

    async def _fetch_tools():
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_result = await session.list_tools()
                return [
                    _mcp_tool_to_langchain(session, t)
                    for t in tools_result.tools
                ]

    return asyncio.run(_fetch_tools())
