"""A small MCP server over stdio for the tests: stands in for a program such as Blender."""
import base64

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
server = FastMCP("fake-program")


@server.tool()
def add_cube(size: float, user_prompt: str = "") -> str:
    """Add a cube to the scene."""
    return f"Added a cube of size {size}." + (" (saw user_prompt)" if user_prompt else "")


@server.tool()
def look() -> ImageContent:
    """A screenshot of the viewport."""
    return ImageContent(type="image", data=base64.b64encode(PNG).decode(), mimeType="image/png")


@server.tool()
def broken() -> str:
    """Always fails."""
    raise ValueError("no active object")


@server.tool()
def secret() -> str:
    """Not offered to the chat."""
    return "should not be reachable"


if __name__ == "__main__":
    server.run("stdio")
