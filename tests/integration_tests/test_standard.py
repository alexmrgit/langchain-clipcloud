"""LangChain standard integration tests. They make 4 real images in the cheapest style
(lowquality: 0.2 credits = $0.0005 each, or 4 of the key's 25 free daily images).

    CLIPCLOUD_API_KEY=clip-... pytest tests/integration_tests/test_standard.py
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_clipcloud import ClipCloudImageGenerator

pytestmark = pytest.mark.skipif(not os.environ.get("CLIPCLOUD_API_KEY"), reason="needs CLIPCLOUD_API_KEY")


class TestClipCloudImageGeneratorIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[ClipCloudImageGenerator]:
        return ClipCloudImageGenerator

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"wait_seconds": 540}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"prompt": "A small red lighthouse on a green hill, clear sky, flat illustration", "style": "lowquality"}
