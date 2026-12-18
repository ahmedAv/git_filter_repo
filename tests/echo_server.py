"""A one-tool MCP server for the integration test."""
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

app = MCPServer("echo")


@app.tool()
def shout(text: str) -> str:
    """Return the text in upper case."""
    return text.upper()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("a", encoding="utf-8") as marker:
            marker.write("started\n")
    app.run()
