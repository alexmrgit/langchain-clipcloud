from __future__ import annotations

from typing import Any

from langchain_tests.unit_tests import ToolsUnitTests

from langchain_clipcloud import ClipCloudGetImage, ClipCloudImageGenerator


class TestClipCloudImageGeneratorUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[ClipCloudImageGenerator]:
        return ClipCloudImageGenerator

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "clip-test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"prompt": "A red fox in a snowy forest at dawn", "style": "HD-HQ"}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"CLIPCLOUD_API_KEY": "clip-from-env"}, {}, {"api_key": "clip-from-env"}


class TestClipCloudGetImageUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[ClipCloudGetImage]:
        return ClipCloudGetImage

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"route": "api_market", "api_key": "market-key"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"creation_id": "a93e3d2a-0000-0000-0000-000000000000", "wait_seconds": 0}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"API_MARKET_KEY": "market-from-env"}, {"route": "api_market"}, {"api_key": "market-from-env"}
