"""Gateway to external tools served over MCP (Model Context Protocol), configured in mcp.json.

mcp.json uses the usual "mcpServers" format (the same as Claude Desktop), so any stdio MCP server can be added:

    {"mcpServers": {"google-search": {"command": "node", "args": ["tools/google-search/dist/src/mcp-server.js"]}}}

Relative paths run from the repository root. MCP_CONFIG points to another file. A missing file or server turns
the matching feature off (Agent only offers search_web when "google-search" is configured).

Each call starts the server, calls one tool and stops it. The Agent passes web_retrieve as the retrieve
function of a second RagAgent, so web results get the same [n] citations and checks as documents.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from rag.generation.types import Point

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
WEB_SERVER, WEB_TOOL = "google-search", "google-search"


def servers() -> dict[str, dict[str, Any]]:
    """The "mcpServers" entries of mcp.json ({} if the file is missing)."""
    path = Path(os.getenv("MCP_CONFIG", ROOT / "mcp.json"))
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("mcpServers", {})


async def call_tool(server: str, tool: str, arguments: dict[str, Any], *, timeout_s: float = 60) -> str:
    """Call one tool on one configured MCP server and return its text output.

    Raises:
        KeyError: the server is not in mcp.json.
        RuntimeError: the tool reported an error.
    """
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import TextContent

    spec = servers()[server]
    params = StdioServerParameters(command=spec["command"], args=spec.get("args", []),
                                   env={**os.environ, **spec.get("env", {})}, cwd=spec.get("cwd", ROOT))
    # shortcut: one server process per call (+~2 s to launch Chromium); keep a session open if latency matters.
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool(tool, arguments, read_timeout_seconds=timeout_s)
    text = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
    if result.is_error:
        raise RuntimeError(f"MCP {server}/{tool} failed: {text[:300]}")
    return text


def web_search_enabled() -> bool:
    return WEB_SERVER in servers()


async def web_retrieve(query: str, filters: Any = None, k: int = 5) -> list[Point]:
    """Google results as Points (title, link, snippet). Same signature as api.rag_service.retrieve.

    Filters only apply to our own documents, so they are ignored. Errors give [] so the answer says
    "no information" instead of failing the turn.
    """
    try:
        text = await call_tool(WEB_SERVER, WEB_TOOL, {"query": query, "limit": k})
        # the server may put a first-run warning before the JSON
        results = json.loads(text[text.index("{"):]).get("results", [])
    except Exception:
        logger.exception("Web search failed")
        return []
    return [Point(title=r.get("title", ""), url=r.get("link", ""), category="web",
                  page_content=r.get("snippet", ""), score=None)
            for r in results if r.get("snippet")][:k]
