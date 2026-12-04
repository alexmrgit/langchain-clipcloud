"""Real calls on each route, skipped when the route's key is not set. Each test makes one image in the
cheapest style (lowquality: $0.0005 on a ClipCloud key, $0.001 on api.market, $0.002 on Apify).

    CLIPCLOUD_API_KEY=clip-... API_MARKET_KEY=... APIFY_TOKEN=... pytest tests/integration_tests/test_live.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import ToolMessage

from langchain_clipcloud import ClipCloudBalance, ClipCloudClient, ClipCloudGetImage, ClipCloudImageGenerator

PROMPT = "A small red lighthouse on a green hill, clear sky, flat illustration"


def call(tool: Any, args: dict[str, Any]) -> ToolMessage:
    msg = tool.invoke({"name": tool.name, "args": args, "id": "1", "type": "tool_call"})
    assert isinstance(msg, ToolMessage)
    return msg


def is_webp(path: str) -> bool:
    data = Path(path).read_bytes()
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP"


direct = pytest.mark.skipif(not os.environ.get("CLIPCLOUD_API_KEY"), reason="needs CLIPCLOUD_API_KEY")


@direct
def test_direct_key_check_and_balance() -> None:
    with ClipCloudClient() as c:
        c.check_key()
    msg = call(ClipCloudBalance(), {})
    assert msg.status != "error" and msg.content.startswith("Balance: ")


@direct
def test_direct_generate_then_get(tmp_path: Path) -> None:
    msg = call(ClipCloudImageGenerator(save_dir=str(tmp_path), wait_seconds=540), {"prompt": PROMPT, "style": "lowquality"})
    print(msg.content)
    assert msg.artifact["status"] == "succeeded", msg.content
    assert is_webp(msg.artifact["files"][0])
    again = call(ClipCloudGetImage(), {"creation_id": msg.artifact["creation_id"], "wait_seconds": 0})
    assert again.artifact["status"] == "succeeded"


@direct
async def test_direct_async(tmp_path: Path) -> None:
    tool = ClipCloudImageGenerator(save_dir=str(tmp_path), wait_seconds=540)
    msg = await tool.ainvoke({"name": tool.name, "args": {"prompt": PROMPT, "style": "lowquality"}, "id": "1", "type": "tool_call"})
    print(msg.content)
    assert msg.artifact["status"] == "succeeded", msg.content
    assert is_webp(msg.artifact["files"][0])


@direct
def test_direct_wrong_key_is_a_clear_error() -> None:
    msg = call(ClipCloudBalance(api_key="clip-wrong"), {})
    assert msg.status == "error" and "not accepted" in msg.content


@pytest.mark.skipif(not os.environ.get("API_MARKET_KEY"), reason="needs API_MARKET_KEY")
def test_api_market_generate(tmp_path: Path) -> None:
    tool = ClipCloudImageGenerator(route="api_market", save_dir=str(tmp_path), wait_seconds=540)
    msg = call(tool, {"prompt": PROMPT, "style": "lowquality"})
    print(msg.content)
    assert msg.artifact["status"] == "succeeded", msg.content
    assert is_webp(msg.artifact["files"][0])


def _apify_actor_exists() -> bool:
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        return False
    res = httpx.get(
        "https://api.apify.com/v2/acts/cliplabs~clipcloud-image-generator", headers={"Authorization": f"Bearer {token}"}, timeout=30
    )
    return res.status_code == 200


@pytest.mark.skipif(not _apify_actor_exists(), reason="needs APIFY_TOKEN and the published Apify actor")
def test_apify_generate(tmp_path: Path) -> None:
    tool = ClipCloudImageGenerator(route="apify", save_dir=str(tmp_path), wait_seconds=900)
    msg = call(tool, {"prompt": PROMPT, "style": "lowquality"})
    print(msg.content)
    assert msg.artifact["status"] == "succeeded", msg.content
    assert is_webp(msg.artifact["files"][0])
