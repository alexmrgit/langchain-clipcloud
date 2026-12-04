"""LangChain tools for ClipCloud text-to-image generation."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, cast

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, model_validator

from langchain_clipcloud._client import (
    FIRST_CHECK_SECONDS,
    KEY_ENV,
    PANEL_URL,
    AsyncClipCloudClient,
    ClipCloudClient,
    ClipCloudError,
    Generation,
    Route,
)
from langchain_clipcloud._styles import DEFAULT_STYLE, STYLES

_STYLE_LIST = ", ".join(f"{name} {w}x{h}" for name, (w, h, _) in STYLES.items())


def _route_from_env() -> Route:
    """CLIPCLOUD_ROUTE, or "direct". A wrong value is reported by the model validation."""
    return cast(Route, os.environ.get("CLIPCLOUD_ROUTE", "direct"))


_DO_NOT_REPEAT = "Do not call clipcloud_generate_image again for this request: that starts and charges a new generation."


class GenerateImageInput(BaseModel):
    """Input for ClipCloudImageGenerator."""

    prompt: str = Field(
        description=(
            "What the image should show: subject, setting, light and composition. English works best. "
            "Avoid asking for text or letters in the image."
        )
    )
    style: str = Field(
        default=DEFAULT_STYLE,
        description=(
            "ClipCloud style; it sets the look, the size and the price. HD-HQ is a good default. "
            "lowquality is the cheapest draft. FullHD-HQ-h / FullHD-HQ-v for wide / tall, photorealistic-1 for photos, "
            f"anime, aquarelle (watercolor), pixel-art, pop-art and more. All styles: {_STYLE_LIST}."
        ),
    )
    negative_prompt: str | None = Field(default=None, description="Things to keep out of the image, e.g. 'text, watermark'.")
    count: int = Field(default=1, ge=1, le=10, description="Number of images, 1 to 10. Make one unless asked for more.")


class GetImageInput(BaseModel):
    """Input for ClipCloudGetImage."""

    creation_id: str = Field(description="The creation_id that clipcloud_generate_image returned.")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=1800, description="How long to wait for the images this time, in seconds. Default: the tool's setting."
    )


class BalanceInput(BaseModel):
    """ClipCloudBalance takes no input."""


class _ClipCloudBase(BaseTool):
    """Connection settings shared by the ClipCloud tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    route: Route = Field(default_factory=_route_from_env)
    """How to pay: "direct" (a ClipCloud API key, default), "api_market" or "apify"."""
    api_key: SecretStr | None = None
    """The key for the route. Defaults to CLIPCLOUD_API_KEY, API_MARKET_KEY or APIFY_TOKEN."""
    base_url: str | None = None
    """Another ClipCloud address for the direct route, for example the mirror https://clipcloud-rumirror.clipai.pro."""
    soft_id: int | None = None
    """Optional ClipCloud developer referral id (direct route). For apps built on ClipCloud whose owner joined
    the referral program: it earns the owner 10% of what the app's users spend, at no extra cost to them."""
    wait_seconds: float = 120
    """How long one call waits for the images before it returns the creation_id with status "running"."""
    save_dir: str | None = None
    """Folder to save the images in. ClipCloud image links are temporary, so set this to keep the images."""

    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"

    _transport: httpx.BaseTransport | None = PrivateAttr(default=None)
    _async_transport: httpx.AsyncBaseTransport | None = PrivateAttr(default=None)
    _sleep: Callable[[float], None] | None = PrivateAttr(default=None)
    _async_sleep: Callable[[float], Awaitable[None]] | None = PrivateAttr(default=None)
    _clock: Callable[[], float] | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _key_from_env(self) -> _ClipCloudBase:
        if self.route not in KEY_ENV:
            raise ValueError("route must be direct, api_market or apify")
        if self.api_key is None and os.environ.get(KEY_ENV[self.route]):
            self.api_key = SecretStr(os.environ[KEY_ENV[self.route]])
        return self

    def _key(self) -> str | None:
        return self.api_key.get_secret_value() if self.api_key else None

    def _client(self) -> ClipCloudClient:
        try:
            return ClipCloudClient(
                self._key(),
                route=self.route,
                base_url=self.base_url,
                soft_id=self.soft_id,
                transport=self._transport,
                sleep=self._sleep or time.sleep,
                clock=self._clock or time.monotonic,
            )
        except ClipCloudError as e:
            raise ToolException(str(e)) from e

    def _async_client(self) -> AsyncClipCloudClient:
        try:
            return AsyncClipCloudClient(
                self._key(),
                route=self.route,
                base_url=self.base_url,
                soft_id=self.soft_id,
                transport=self._async_transport,
                sleep=self._async_sleep or asyncio.sleep,
                clock=self._clock or time.monotonic,
            )
        except ClipCloudError as e:
            raise ToolException(str(e)) from e

    # ----- results -----

    def _file_path(self, gen: Generation, index: int, ext: str) -> Path:
        short = re.sub(r"[^A-Za-z0-9]", "", gen.creation_id)[:8] or "image"
        folder = Path(self.save_dir or ".").expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"clipcloud-{short}-{index + 1}.{ext}"

    def _result(self, gen: Generation, files: list[str], save_note: str, waited: float) -> tuple[str, dict[str, Any]]:
        if gen.status == "failed":
            raise ToolException(f"{gen.message or 'The generation failed.'} (creation_id {gen.creation_id})")
        artifact: dict[str, Any] = {
            "creation_id": gen.creation_id,
            "status": gen.status,
            "image_urls": gen.image_urls,
            "files": files,
            "censored": gen.censored,
            "cost_usd": gen.cost_usd,
            "cost_credits": gen.cost_credits,
            "free_images_used": gen.free_images_used,
            "message": gen.message,
        }
        if gen.status == "running":
            text = (
                f"Not ready after {round(waited)} seconds. The generation keeps going: call clipcloud_get_image with "
                f'creation_id "{gen.creation_id}" to wait for it. {_DO_NOT_REPEAT}'
            )
            if gen.message:
                text += f" Last check: {gen.message}"
            return text, artifact
        lines = [f"Done: {len(gen.image_urls)} image(s), creation_id {gen.creation_id}."]
        for i, url in enumerate(gen.image_urls):
            where = files[i] if i < len(files) else url
            lines.append(f"Image {i + 1}: {where}")
        if not files:
            lines.append("The image links are temporary: download the images soon.")
        if gen.cost_credits is not None:
            lines.append(f"Cost: {gen.cost_credits:g} credits (${gen.cost_usd or 0:.4f}).")
        elif gen.cost_usd is not None:
            lines.append(f"Cost: ${gen.cost_usd:.4f}.")
        if gen.free_images_used:
            lines.append(f"Paid with {gen.free_images_used} of today's free images.")
        if gen.message:
            lines.append(gen.message)
        if save_note:
            lines.append(save_note)
        return "\n".join(lines), artifact

    def _finish(self, client: ClipCloudClient, gen: Generation, waited: float) -> tuple[str, dict[str, Any]]:
        files: list[str] = []
        note = ""
        if gen.status == "succeeded" and self.save_dir:
            try:
                for i, url in enumerate(gen.image_urls):
                    data, ext = client.download(url)
                    path = self._file_path(gen, i, ext)
                    path.write_bytes(data)
                    files.append(str(path))
            except (ClipCloudError, OSError) as e:
                note = f"Could not save every image: {e} The links still work for a while."
        return self._result(gen, files, note, waited)

    async def _afinish(self, client: AsyncClipCloudClient, gen: Generation, waited: float) -> tuple[str, dict[str, Any]]:
        files: list[str] = []
        note = ""
        if gen.status == "succeeded" and self.save_dir:
            try:
                for i, url in enumerate(gen.image_urls):
                    data, ext = await client.download(url)
                    path = self._file_path(gen, i, ext)
                    path.write_bytes(data)
                    files.append(str(path))
            except (ClipCloudError, OSError) as e:
                note = f"Could not save every image: {e} The links still work for a while."
        return self._result(gen, files, note, waited)


class ClipCloudImageGenerator(_ClipCloudBase):
    """Makes images from a text prompt with ClipCloud, ClipLabs' own text-to-image service, in 35 styles.

    The tool starts one generation and waits up to ``wait_seconds`` for it. When the images are not ready yet,
    it returns the creation_id with status "running"; call ClipCloudGetImage with it. Calling this tool again
    starts and charges a new generation. Both sync and async calls are supported (``invoke`` and ``ainvoke``).

    Setup:
        Install the package and set a key. A free ClipCloud API key gives 25 images a day.

        .. code-block:: bash

            pip install -U langchain-clipcloud
            export CLIPCLOUD_API_KEY="clip-..."

    Instantiate:
        .. code-block:: python

            from langchain_clipcloud import ClipCloudImageGenerator

            tool = ClipCloudImageGenerator(save_dir="images")
            # or pay through api.market or Apify:
            # ClipCloudImageGenerator(route="api_market")  # reads API_MARKET_KEY
            # ClipCloudImageGenerator(route="apify")       # reads APIFY_TOKEN

    Invoke:
        .. code-block:: python

            tool.invoke({"prompt": "A red fox in a snowy forest at dawn", "style": "HD-HQ"})
    """

    name: str = "clipcloud_generate_image"
    description: str = (
        "Make images from a text prompt with ClipCloud in one of 35 styles (photo, anime, watercolor, pixel art, "
        "Full HD, 4K). Waits for the images and returns their links or file paths. If the result says it is not "
        "ready, call clipcloud_get_image with the creation_id; never call this tool again for the same request, "
        "because each call starts and charges a new generation."
    )
    args_schema: type[BaseModel] = GenerateImageInput

    def _run(
        self,
        prompt: str,
        style: str = DEFAULT_STYLE,
        negative_prompt: str | None = None,
        count: int = 1,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        with self._client() as client:
            clock = self._clock or time.monotonic
            started = clock()
            try:
                creation_id = client.start(prompt, style, count=count, negative_prompt=negative_prompt)
                gen = client.wait(creation_id, self.wait_seconds, first_delay=FIRST_CHECK_SECONDS)
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
            return self._finish(client, gen, clock() - started)

    async def _arun(
        self,
        prompt: str,
        style: str = DEFAULT_STYLE,
        negative_prompt: str | None = None,
        count: int = 1,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        async with self._async_client() as client:
            clock = self._clock or time.monotonic
            started = clock()
            try:
                creation_id = await client.start(prompt, style, count=count, negative_prompt=negative_prompt)
                gen = await client.wait(creation_id, self.wait_seconds, first_delay=FIRST_CHECK_SECONDS)
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
            return await self._afinish(client, gen, clock() - started)


class ClipCloudGetImage(_ClipCloudBase):
    """Checks a ClipCloud generation by its creation_id and waits for the images. Free and safe to repeat.

    Instantiate:
        .. code-block:: python

            from langchain_clipcloud import ClipCloudGetImage

            tool = ClipCloudGetImage(save_dir="images")
            tool.invoke({"creation_id": "..."})
    """

    name: str = "clipcloud_get_image"
    description: str = (
        "Check a ClipCloud generation by the creation_id that clipcloud_generate_image returned, and wait for its "
        "images. Free and safe to repeat until the images are ready. Small styles take 1 to 5 minutes, Full HD "
        "and 4K up to 15 minutes or more."
    )
    args_schema: type[BaseModel] = GetImageInput

    def _run(
        self,
        creation_id: str,
        wait_seconds: int | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        seconds = self.wait_seconds if wait_seconds is None else wait_seconds
        with self._client() as client:
            clock = self._clock or time.monotonic
            started = clock()
            try:
                gen = client.wait(creation_id, seconds)
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
            return self._finish(client, gen, clock() - started)

    async def _arun(
        self,
        creation_id: str,
        wait_seconds: int | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> tuple[str, dict[str, Any]]:
        seconds = self.wait_seconds if wait_seconds is None else wait_seconds
        async with self._async_client() as client:
            clock = self._clock or time.monotonic
            started = clock()
            try:
                gen = await client.wait(creation_id, seconds)
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
            return await self._afinish(client, gen, clock() - started)


class ClipCloudBalance(_ClipCloudBase):
    """Shows the paid balance and the free images left today for a ClipCloud API key (direct route)."""

    name: str = "clipcloud_get_balance"
    description: str = (
        "Show the ClipCloud balance in credits and dollars and the free images left today. "
        "Works for a ClipCloud API key; api.market and Apify show the balance on their own sites."
    )
    args_schema: type[BaseModel] = BalanceInput

    def _text(self, credits: float, usd: float, free: int) -> str:
        return f"Balance: {credits:g} credits (${usd:.4f}). Free images left today: {free}. Top up: {PANEL_URL}"

    def _run(self, run_manager: CallbackManagerForToolRun | None = None) -> tuple[str, dict[str, Any]]:
        with self._client() as client:
            try:
                b = client.balance()
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
        return self._text(b.balance_credits, b.balance_usd, b.free_images_left_today), b.__dict__.copy()

    async def _arun(self, run_manager: AsyncCallbackManagerForToolRun | None = None) -> tuple[str, dict[str, Any]]:
        async with self._async_client() as client:
            try:
                b = await client.balance()
            except ClipCloudError as e:
                raise ToolException(str(e)) from e
        return self._text(b.balance_credits, b.balance_usd, b.free_images_left_today), b.__dict__.copy()


class ClipCloudToolkit(BaseToolkit):
    """The ClipCloud tools with one shared connection: generate, get image and (for a ClipCloud key) balance.

    .. code-block:: python

        from langchain_clipcloud import ClipCloudToolkit

        tools = ClipCloudToolkit(save_dir="images").get_tools()
    """

    route: Route = Field(default_factory=_route_from_env)
    api_key: SecretStr | None = None
    base_url: str | None = None
    soft_id: int | None = None
    wait_seconds: float = 120
    save_dir: str | None = None

    def get_tools(self) -> list[BaseTool]:
        """The tools for this connection. The balance tool is added only for a ClipCloud API key."""
        settings = self.model_dump()
        tools: list[BaseTool] = [ClipCloudImageGenerator(**settings), ClipCloudGetImage(**settings)]
        if self.route == "direct":
            tools.append(ClipCloudBalance(**settings))
        return tools
