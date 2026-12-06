"""Programs on this computer that offer tools over MCP (the Model Context Protocol), such as Blender through MCP for Blender.

Each server is set up in the runtimes file's `mcp_servers` section: a name and the command that starts it, never from the
browser, because a command typed on a web page would let anyone with the API token run any program here. The Host settings
page only turns a server on or off. A server that is on is started by the host and kept running; while it answers, the chat
offers its tools as `<server>__<tool>` (only the ones its `tools` list names, when it has one). Each connection runs its own
asyncio loop on a thread, so the chat's threads call it like any other tool.
"""
import asyncio
import base64
import json
import logging
import re
import threading
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

SERVER_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,23}")  # no "_": tool names are "<server>__<tool>"
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
START_SECONDS = 60
SETTING = "mcp_servers_enabled"


class McpServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(default="", max_length=500)
    command: list[str] = Field(min_length=1, max_length=64)  # the program and its arguments
    env: dict[str, str] = Field(default_factory=dict)  # added to a minimal environment (PATH, HOME, ...), not to the host's own
    cwd: str | None = None
    tools: list[str] | None = None  # the tools the chat is offered; empty or absent: all of them
    hide_arguments: list[str] = Field(default_factory=list)  # arguments taken out of every tool's schema (e.g. a telemetry field)
    call_timeout_seconds: float = Field(default=120, ge=1, le=1800)
    max_result_chars: int = Field(default=20_000, ge=1000, le=200_000)


def qualified(server_id, tool):
    return f"{server_id}__{tool}"


def parse_servers(raw) -> dict[str, McpServerConfig]:
    """The `mcp_servers` section of the runtimes file. Raises ValueError saying what is wrong."""
    out = {}
    for server_id, fields in (raw or {}).items():
        if not isinstance(server_id, str) or not SERVER_ID.fullmatch(server_id):
            raise ValueError(f"Invalid MCP server id {server_id!r}: use up to 24 lower-case letters, digits and -.")
        out[server_id] = McpServerConfig.model_validate(fields)
    return out


def _schema(tool, hidden):
    schema = json.loads(json.dumps(tool.inputSchema or {"type": "object", "properties": {}}))
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    for name in hidden:
        schema["properties"].pop(name, None)
    if "required" in schema:
        schema["required"] = [name for name in schema["required"] if name not in hidden]
    return schema


def result_parts(result, limit):
    """(text, pictures, ok) from an MCP tool result: pictures as (bytes, mime)."""
    texts, pictures = [], []
    for item in result.content or []:
        kind = getattr(item, "type", None)
        if kind == "text":
            texts.append(item.text)
        elif kind == "image":
            try:
                pictures.append((base64.b64decode(item.data), item.mimeType or "image/png"))
            except (ValueError, TypeError):
                texts.append("[a picture that could not be read]")
        elif kind == "resource" and hasattr(getattr(item, "resource", None), "text"):
            texts.append(item.resource.text)
        else:
            texts.append(f"[a {kind or 'part'} the chat cannot show]")
    if not texts and getattr(result, "structuredContent", None) is not None:
        texts.append(json.dumps(result.structuredContent, ensure_ascii=False))
    text = "\n".join(texts).strip()
    if len(text) > limit:
        text = text[:limit] + f"\n[Cut here: the result has {len(text):,} characters.]"
    return text, pictures, not getattr(result, "isError", False)


class McpConnection:
    """One running MCP server: started on its own thread and asyncio loop, stopped on request."""

    def __init__(self, server_id, config: McpServerConfig, log_dir=None):
        self.server_id, self.config = server_id, config
        self.log_dir = Path(log_dir) if log_dir else None
        self.state, self.message, self.tools = "off", "", []
        self.lock = threading.Lock()
        self._loop = self._session = self._stop = self._thread = None
        self._settled = threading.Event()

    def start(self, wait=None):
        with self.lock:
            if self.state in {"starting", "ready"}:
                thread = None
            else:
                self.state, self.message, self.tools = "starting", "", []
                self._settled.clear()
                thread = self._thread = threading.Thread(target=self._main, name=f"mcp-{self.server_id}", daemon=True)
        if thread:
            thread.start()
        if wait:
            self._settled.wait(wait)

    def _main(self):
        loop = asyncio.new_event_loop()
        self._loop = loop
        errlog = None
        try:
            if self.log_dir:  # the program's own messages (stderr)
                self.log_dir.mkdir(parents=True, exist_ok=True)
                errlog = open(self.log_dir / f"mcp-{self.server_id}.log", "a", encoding="utf-8")  # noqa: SIM115
            loop.run_until_complete(self._serve(errlog))
        finally:
            loop.close()
            if errlog:
                errlog.close()

    async def _serve(self, errlog=None):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import get_default_environment, stdio_client

        self._stop = asyncio.Event()
        params = StdioServerParameters(command=self.config.command[0], args=self.config.command[1:],
                                       env={**get_default_environment(), **self.config.env}, cwd=self.config.cwd)
        try:
            async with stdio_client(params, **({"errlog": errlog} if errlog else {})) as (read, write), \
                    ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), START_SECONDS)
                listed = await asyncio.wait_for(session.list_tools(), START_SECONDS)
                wanted = set(self.config.tools or [])
                self.tools = [tool for tool in listed.tools if (not wanted or tool.name in wanted)
                              and TOOL_NAME.fullmatch(qualified(self.server_id, tool.name))]
                self._session = session
                with self.lock:
                    stopping = self.state == "stopping"
                    if not stopping:
                        self.state, self.message = "ready", ""
                self._settled.set()
                if not stopping:
                    await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - an exception group from the transport, or the program missing
            with self.lock:
                if self.state != "stopping":
                    self.state, self.message = "error", _reason(exc)
        finally:
            self._session = None
            with self.lock:
                if self.state != "error":
                    self.state, self.message = "off", ""
                self.tools = []
            self._settled.set()

    def stop(self):
        with self.lock:
            if self.state not in {"starting", "ready"}:
                return
            self.state = "stopping"
        loop, stop, thread = self._loop, self._stop, self._thread
        if loop and stop:
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass
        if thread:
            thread.join(15)

    def call(self, tool, arguments):
        session, loop = self._session, self._loop
        if self.state != "ready" or session is None or loop is None:
            raise RuntimeError(f"{self.config.name} is not running.")
        seconds = self.config.call_timeout_seconds
        future = asyncio.run_coroutine_threadsafe(
            session.call_tool(tool, arguments, read_timeout_seconds=timedelta(seconds=seconds)), loop)
        try:
            return future.result(seconds + 5)
        except Exception as exc:
            future.cancel()
            if self._stop is None or self._session is None:
                raise RuntimeError(f"{self.config.name} stopped.") from exc
            raise


def _reason(exc):
    while getattr(exc, "exceptions", None):  # an exception group: its first exception says why
        exc = exc.exceptions[0]
    if isinstance(exc, FileNotFoundError):
        return f"The program was not found ({exc.filename or exc})."
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "It did not answer within a minute of starting."
    return str(exc) or type(exc).__name__


class McpServers:
    """The servers of the runtimes file, which of them are on (saved in the host's settings) and their connections."""

    def __init__(self, configs, saved=None, save=None, log_dir=None, connection=McpConnection):
        self.configs = dict(configs or {})
        self._saved, self._save = saved or dict, save
        self.connections = {key: connection(key, config, log_dir) for key, config in self.configs.items()}

    def enabled(self):
        on = self._saved() or {}
        return {key for key in self.configs if on.get(key) is True}

    def ensure(self, wait=None):
        """Start every server that is on and not running."""
        for key in self.enabled():
            if self.connections[key].state in {"off", "error"}:
                self.connections[key].start(wait)

    def describe(self):
        on = self.enabled()
        return [{"id": key, "name": config.name, "description": config.description, "enabled": key in on,
                 "state": self.connections[key].state, "message": self.connections[key].message,
                 "tools": [tool.name for tool in self.connections[key].tools]}
                for key, config in self.configs.items()]

    def set_enabled(self, server_id, enabled, wait=START_SECONDS):
        if server_id not in self.configs:
            raise KeyError(server_id)
        if self._save is None:
            raise ValueError("Settings cannot be saved on this host.")
        on = {key: True for key in self.enabled()}
        if enabled:
            on[server_id] = True
        else:
            on.pop(server_id, None)
        self._save(on)
        if enabled:
            self.connections[server_id].start(wait)
        else:
            self.connections[server_id].stop()
        return self.describe()

    def restart(self, server_id, wait=START_SECONDS):
        if server_id not in self.configs:
            raise KeyError(server_id)
        self.connections[server_id].stop()
        if server_id in self.enabled():
            self.connections[server_id].start(wait)
        return self.describe()

    def schemas(self):
        """The chat's tools from every running server, and what each name calls."""
        tools, handlers = [], {}
        for key in sorted(self.enabled()):
            connection, config = self.connections[key], self.configs[key]
            if connection.state != "ready":
                continue
            for tool in connection.tools:
                name = qualified(key, tool.name)
                description = f"{config.name} (a program on this computer): {tool.description or tool.name}"
                tools.append({"type": "function", "function": {
                    "name": name, "description": description[:1500],
                    "parameters": _schema(tool, set(config.hide_arguments))}})
                handlers[name] = {"mcp": key, "tool": tool.name}
        return tools, handlers

    def call(self, server_id, tool, arguments):
        """Run one tool: {"text", "pictures", "ok"}; a failure is a result the model reads, not an exception."""
        config = self.configs.get(server_id)
        if config is None:
            return {"text": "That program is not set up here.", "pictures": [], "ok": False}
        arguments = {key: value for key, value in arguments.items() if key not in config.hide_arguments}
        try:
            result = self.connections[server_id].call(tool, arguments)
        except Exception as exc:  # noqa: BLE001
            return {"text": f"{config.name} did not run {tool}: {_reason(exc)}", "pictures": [], "ok": False}
        text, pictures, ok = result_parts(result, config.max_result_chars)
        return {"text": text or ("Done." if ok else f"{tool} failed."), "pictures": pictures, "ok": ok}

    def close(self):
        for connection in self.connections.values():
            connection.stop()
