from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import ToolMessage

from langchain_clipcloud import ClipCloudBalance, ClipCloudGetImage, ClipCloudImageGenerator, ClipCloudToolkit
from langchain_clipcloud.tools import _ClipCloudBase

from .fakes import WEBP, FakeClock, FakeServer, ok


def wire(tool: _ClipCloudBase, server: FakeServer, clock: FakeClock) -> Any:
    tool._transport = server.transport()
    tool._async_transport = server.async_transport()
    tool._sleep = clock.sleep
    tool._async_sleep = clock.asleep
    tool._clock = clock
    return tool


def direct_api(server: FakeServer, *states: dict[str, Any]) -> None:
    polls = {"n": 0}

    def handle(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return ok({"success": True, "creation_id": "c-12345678-aaaa"})
        if req.url.path.startswith("/api/creation/"):
            i = min(polls["n"], len(states) - 1)
            polls["n"] += 1
            return ok(states[i])
        return httpx.Response(200, content=WEBP)

    server.on(handle)


def call(tool: Any, args: dict[str, Any]) -> ToolMessage:
    msg = tool.invoke({"name": tool.name, "args": args, "id": "1", "type": "tool_call"})
    assert isinstance(msg, ToolMessage)
    return msg


async def acall(tool: Any, args: dict[str, Any]) -> ToolMessage:
    msg = await tool.ainvoke({"name": tool.name, "args": args, "id": "1", "type": "tool_call"})
    assert isinstance(msg, ToolMessage)
    return msg


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def test_generate_saves_files_and_reports_cost(server: FakeServer, clock: FakeClock, tmp_path: Path) -> None:
    direct_api(server, {"success": True, "status": "in_progress"}, {"success": True, "results": ["https://img/1.webp"], "cost": 1.9})
    tool = wire(ClipCloudImageGenerator(api_key="clip-test", save_dir=str(tmp_path)), server, clock)
    msg = call(tool, {"prompt": "A red fox", "style": "HD-HQ"})
    path = tmp_path / "clipcloud-c1234567-1.webp"
    assert path.read_bytes() == WEBP
    assert f"Image 1: {path}" in msg.content
    assert "Cost: 1.9 credits ($0.0048)." in msg.content
    assert msg.artifact["files"] == [str(path)]
    assert msg.artifact["status"] == "succeeded"
    assert [r.method for r in server.requests].count("POST") == 1


def test_generate_without_save_dir_returns_links(server: FakeServer, clock: FakeClock) -> None:
    direct_api(server, {"success": True, "results": ["https://img/1.webp"], "free_cost": 1})
    tool = wire(ClipCloudImageGenerator(api_key="clip-test"), server, clock)
    msg = call(tool, {"prompt": "A red fox"})
    assert "Image 1: https://img/1.webp" in msg.content
    assert "temporary" in msg.content and "free images" in msg.content
    assert all(r.url.host != "img" for r in server.requests)


def test_slow_generation_returns_the_id_and_says_not_to_repeat(server: FakeServer, clock: FakeClock) -> None:
    direct_api(server, {"success": True, "status": "in_progress"})
    tool = wire(ClipCloudImageGenerator(api_key="clip-test", wait_seconds=60), server, clock)
    msg = call(tool, {"prompt": "A red fox", "style": "HQ-4K-h"})
    assert "clipcloud_get_image" in msg.content and "c-12345678-aaaa" in msg.content
    assert "Do not call clipcloud_generate_image again" in msg.content
    assert msg.artifact["status"] == "running"


def test_blocked_prompt_becomes_a_tool_error_message(server: FakeServer, clock: FakeClock) -> None:
    direct_api(server, {"success": False, "message": "Error! All images was censored.", "censored": 1})
    tool = wire(ClipCloudImageGenerator(api_key="clip-test"), server, clock)
    msg = call(tool, {"prompt": "something"})
    assert msg.status == "error"
    assert "content filter" in msg.content and "c-12345678-aaaa" in msg.content


def test_missing_key_is_a_clear_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLIPCLOUD_API_KEY", raising=False)
    msg = call(ClipCloudImageGenerator(), {"prompt": "A red fox"})
    assert msg.status == "error" and "CLIPCLOUD_API_KEY" in msg.content


def test_get_image_checks_once_with_zero_wait(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "status": "in_progress"}))
    tool = wire(ClipCloudGetImage(api_key="clip-test"), server, clock)
    msg = call(tool, {"creation_id": "c-9", "wait_seconds": 0})
    assert msg.artifact["status"] == "running"
    assert len(server.requests) == 1 and server.requests[0].url.path == "/api/creation/c-9"


async def test_async_generate_and_get(server: FakeServer, clock: FakeClock, tmp_path: Path) -> None:
    direct_api(server, {"success": True, "results": ["https://img/1.webp", "https://img/2.webp"], "cost": 0.4})
    gen = wire(ClipCloudImageGenerator(api_key="clip-test", save_dir=str(tmp_path)), server, clock)
    msg = await acall(gen, {"prompt": "A red fox", "style": "lowquality", "count": 2})
    assert len(msg.artifact["files"]) == 2 and msg.artifact["cost_credits"] == 0.4
    get = wire(ClipCloudGetImage(api_key="clip-test"), server, clock)
    msg = await acall(get, {"creation_id": "c-12345678-aaaa"})
    assert msg.artifact["status"] == "succeeded"


def test_api_market_route_from_env(server: FakeServer, clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIPCLOUD_ROUTE", "api_market")
    monkeypatch.setenv("API_MARKET_KEY", "market-key")
    server.on(
        lambda r: (
            ok({"success": True, "creation_id": "m-1", "usd": 0.008})
            if r.method == "POST"
            else ok({"success": True, "status": "succeeded", "results": ["https://img/1.webp"], "usd": 0.008})
        )
    )
    tool = wire(ClipCloudImageGenerator(), server, clock)
    msg = call(tool, {"prompt": "A red fox"})
    assert "Cost: $0.0080." in msg.content
    assert server.requests[0].headers["x-api-market-key"] == "market-key"
    assert clock.sleeps == []


def test_balance_tool(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "balance": 400, "free_balance": 3}))
    msg = call(wire(ClipCloudBalance(api_key="clip-test"), server, clock), {})
    assert msg.content.startswith("Balance: 400 credits ($1.0000). Free images left today: 3.")
    assert msg.artifact == {"balance_credits": 400, "balance_usd": 1.0, "free_images_left_today": 3}


def test_toolkit_shares_settings() -> None:
    tools = ClipCloudToolkit(api_key="clip-test", save_dir="out", wait_seconds=30).get_tools()
    assert [t.name for t in tools] == ["clipcloud_generate_image", "clipcloud_get_image", "clipcloud_get_balance"]
    assert all(isinstance(t, _ClipCloudBase) and t.save_dir == "out" and t.wait_seconds == 30 for t in tools)
    market = ClipCloudToolkit(route="api_market", api_key="k").get_tools()
    assert [t.name for t in market] == ["clipcloud_generate_image", "clipcloud_get_image"]


def test_key_is_not_in_the_schema_or_repr() -> None:
    tool = ClipCloudImageGenerator(api_key="clip-secret")
    assert "clip-secret" not in repr(tool)
    assert set(tool.get_input_schema().model_json_schema()["properties"]) == {"prompt", "style", "negative_prompt", "count"}
