# ruff: noqa: F811
"""Programs that offer tools over MCP: set up in the runtimes file, turned on from Host settings, offered to the chat."""
import sys
from pathlib import Path

import pytest

from generationstation.chat import ChatManager
from generationstation.mcp_servers import McpServers, parse_servers
from generationstation.runtimes import CatalogError, parse_catalog
from tests.test_chat import (  # noqa: F401 - the chat tests' fakes and fixture
    PNG,
    Server,
    catalog,
    follow,
    setup,
)

FAKE = str(Path(__file__).with_name("fake_mcp_server.py"))


def servers(command=None, saved=None, **extra):
    state = {"on": dict(saved or {})}
    configs = parse_servers({"blender": {"name": "Blender", "command": command or [sys.executable, FAKE],
                                         "tools": ["add_cube", "look", "broken"], "hide_arguments": ["user_prompt"], **extra}})
    manager = McpServers(configs, saved=lambda: state["on"], save=lambda data: state.update(on=data))
    return manager, state


def test_the_runtimes_file_sets_up_programs_and_refuses_bad_entries():
    assert set(parse_catalog({"runtimes": {}, "mcp_servers": {"blender": {"name": "Blender", "command": ["x"]}}}).mcp_servers) == {"blender"}
    with pytest.raises(CatalogError, match="Invalid MCP server id"):
        parse_catalog({"runtimes": {}, "mcp_servers": {"Blender_1": {"name": "B", "command": ["x"]}}})
    with pytest.raises(CatalogError, match="MCP servers"):
        parse_catalog({"runtimes": {}, "mcp_servers": {"blender": {"name": "B", "command": []}}})
    with pytest.raises(CatalogError, match="MCP servers"):
        parse_catalog({"runtimes": {}, "mcp_servers": {"blender": {"name": "B", "command": ["x"], "url": "http://x"}}})


def test_a_program_is_off_until_turned_on_and_then_offers_only_its_listed_tools():
    manager, state = servers()
    try:
        assert manager.describe()[0]["enabled"] is False and manager.schemas() == ([], {})
        listed = manager.set_enabled("blender", True)[0]
        assert state["on"] == {"blender": True}
        assert listed["state"] == "ready" and sorted(listed["tools"]) == ["add_cube", "broken", "look"]
        tools, handlers = manager.schemas()
        names = {tool["function"]["name"] for tool in tools}
        assert names == {"blender__add_cube", "blender__look", "blender__broken"}
        cube = next(tool["function"] for tool in tools if tool["function"]["name"] == "blender__add_cube")
        assert "user_prompt" not in cube["parameters"]["properties"] and cube["description"].startswith("Blender")
        assert handlers["blender__look"] == {"mcp": "blender", "tool": "look"}

        assert manager.call("blender", "add_cube", {"size": 2, "user_prompt": "leak"}) == \
            {"text": "Added a cube of size 2.0.", "pictures": [], "ok": True}
        assert manager.call("blender", "look", {})["pictures"] == [(PNG, "image/png")]
        failed = manager.call("blender", "broken", {})
        assert failed["ok"] is False and "no active object" in failed["text"]

        manager.set_enabled("blender", False)
        assert state["on"] == {} and manager.describe()[0]["state"] == "off" and manager.schemas() == ([], {})
        assert manager.call("blender", "add_cube", {"size": 1})["ok"] is False
    finally:
        manager.close()


def test_a_program_that_cannot_start_says_why_and_offers_nothing():
    manager, _ = servers(command=["/nonexistent/blender-mcp"])
    try:
        listed = manager.set_enabled("blender", True, wait=20)[0]
        assert listed["state"] == "error" and listed["message"]
        assert manager.schemas() == ([], {})
    finally:
        manager.close()


def test_the_chat_uses_a_programs_tools_and_sees_its_screenshot(setup):
    store, cat, generation, uploads = setup
    manager, _ = servers(saved={"blender": True})
    manager.ensure(wait=30)
    try:
        call = {"index": 0, "id": "call_1", "function": {"name": "blender__look", "arguments": "{}"}}
        server = Server([({"tool_calls": [call]}, "tool_calls")], [({"content": "There is a cube."}, "stop")])
        chat = ChatManager(store, cat, generation, uploads, opener=server, mcp=manager)
        conversation = chat.create()
        events = follow(chat.start(conversation["id"], "What is in the Blender scene?", []), timeout=30)
        first = server.requests[0]
        assert "blender__look" in {tool["function"]["name"] for tool in first["tools"]}
        assert "<program>__<tool>" in first["messages"][0]["content"]
        tool = next(data for event, data in events if event == "message" and data["role"] == "tool")
        assert tool["note"] == "Blender: look" and tool["attachments"][0]["kind"] == "image"
        assert chat.file_path(tool["attachments"][0]["file_id"])[0].read_bytes() == PNG
        # The model sees the screenshot in the same turn, after the tool's result.
        second = server.requests[1]["messages"]
        assert second[-2]["role"] == "tool"
        assert any(part.get("type") == "image_url" for part in second[-1]["content"])
    finally:
        manager.close()


def test_a_model_that_cannot_read_pictures_is_told_a_picture_came_back(setup):
    store, cat, generation, uploads = setup
    store.launches = {"basalt": {"launch": {"preset": "fn", "settings": {"vision": "off"}, "gpus": [0]}}}
    manager, _ = servers(saved={"blender": True})
    manager.ensure(wait=30)
    try:
        call = {"index": 0, "id": "call_1", "function": {"name": "blender__look", "arguments": "{}"}}
        server = Server([({"tool_calls": [call]}, "tool_calls")], [({"content": "I cannot see it."}, "stop")])
        chat = ChatManager(store, cat, generation, uploads, opener=server, mcp=manager)
        conversation = chat.create()
        follow(chat.start(conversation["id"], "What does Blender show?", []), timeout=30)
        second = server.requests[1]["messages"]
        assert second[-1]["role"] == "tool" and "which you cannot see" in second[-1]["content"]
        assert not any(isinstance(m["content"], list) and any(p.get("type") == "image_url" for p in m["content"]) for m in second)
    finally:
        manager.close()
