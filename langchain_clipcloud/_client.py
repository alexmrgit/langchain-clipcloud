"""ClipCloud API client, sync and async.

ClipCloud is ClipLabs' own text-to-image service: one POST starts a generation, then GET requests
check it until the image links are ready. There are three ways to pay, with the same result:

- ``direct``: https://clipcloud.clipai.pro, header ``Authorization: Bearer clip-...``
- ``api_market``: https://prod.api.market/api/v1/cliplabs/clipcloud, header ``x-api-market-key``
- ``apify``: the Apify actor ``cliplabs/clipcloud-image-generator``, header ``Authorization: Bearer <Apify token>``

Rules kept on every route:

- the request that starts a generation is sent once and never repeated automatically,
  because a repeat can start and charge a second generation;
- checking a generation is free, so checks are repeated on temporary errors;
- image links are temporary, so download the images right away.

Requests are built and answers are read by plain functions; the sync and async clients only send.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal, cast
from urllib.parse import quote

import httpx

from langchain_clipcloud._styles import normalize_style
from langchain_clipcloud._version import __version__

Route = Literal["direct", "api_market", "apify"]
ROUTES: tuple[Route, ...] = ("direct", "api_market", "apify")
Status = Literal["succeeded", "running", "failed"]

USER_AGENT = f"langchain-clipcloud/{__version__}"
DIRECT_BASE = "https://clipcloud.clipai.pro"
API_MARKET_BASE = "https://prod.api.market/api/v1/cliplabs/clipcloud"
APIFY_BASE = "https://api.apify.com/v2"
APIFY_ACTOR = "cliplabs~clipcloud-image-generator"
PANEL_URL = "https://clipcloud.cliplabs.top/panel/"
CREDIT_USD = 0.0025  #: 1 ClipCloud credit in US dollars
MAX_COUNT = 10
POLL_SECONDS = 30.0  #: the direct API asks to check a generation about every 30 seconds
FIRST_CHECK_SECONDS = 15.0
POST_TIMEOUT = 60.0  #: under load ClipCloud may hold the answer to a POST for 18-35 seconds

#: Environment variable with the key for each route.
KEY_ENV: dict[Route, str] = {"direct": "CLIPCLOUD_API_KEY", "api_market": "API_MARKET_KEY", "apify": "APIFY_TOKEN"}

_MAYBE_STARTED = (
    "The generation may have started anyway and may be charged, so the request was not sent again. "
    "Check your balance or history before you try again."
)
_BLOCKED = "The content filter blocked all images. You were not charged. Rephrase the prompt and try again."


class ClipCloudError(Exception):
    """An error whose text is safe and useful to show to the user or the agent."""


class TransientError(ClipCloudError):
    """A temporary problem (network, 429, 502-504). The generation may still be fine: check again later."""


class NotFoundError(ClipCloudError):
    """ClipCloud could not return the generation (HTTP 400, 404 or 500). A 500 can also be a short server error."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


SERVER_ERRORS_ALLOWED = 2  #: how many 500 answers in a row a wait accepts as temporary


@dataclass
class Generation:
    """State of one generation.

    ``creation_id`` is the ClipCloud creation id on the direct and api.market routes and the Apify run id
    on the Apify route.
    """

    creation_id: str
    status: Status
    image_urls: list[str] = field(default_factory=list)
    censored: int = 0
    cost_credits: float | None = None
    cost_usd: float | None = None
    free_images_used: int | None = None
    message: str = ""


@dataclass
class Balance:
    balance_credits: float
    balance_usd: float
    free_images_left_today: int


@dataclass(frozen=True)
class _Request:
    method: str
    url: str
    timeout: float
    json: dict[str, Any] | None = None
    params: dict[str, str] | None = None


@dataclass
class _Reply:
    status: int
    body: dict[str, Any]
    raw: Any


def _clean(text: Any) -> str:
    out = str(text or "").replace("​", "").replace("﻿", "").strip()
    if out.lower().startswith("error!"):
        out = out[6:].strip()
    return out[:400]


def credits_to_usd(credits: float) -> float:
    """ClipCloud credits in dollars, rounded half up to 4 places (1 credit = $0.0025)."""
    return float((Decimal(str(credits)) * Decimal("0.0025")).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _reply(response: httpx.Response) -> _Reply:
    try:
        raw: Any = response.json()
    except ValueError:
        raw = response.text[:300]
    if isinstance(raw, dict):
        body = raw
    elif isinstance(raw, str) and raw:
        body = {"message": raw, "not_json": True}
    else:
        body = {}
    return _Reply(response.status_code, body, raw)


def _error_text(body: dict[str, Any]) -> str:
    err = body.get("error")
    if isinstance(err, dict):
        return _clean(err.get("message") or err.get("type"))
    text = _clean(body.get("message") or err)
    details = body.get("errors")
    if isinstance(details, dict):
        extra = " ".join(str(v) for value in details.values() for v in (value if isinstance(value, list) else [value]))
        if extra:
            text = f"{_sentence(text)} {extra}" if text else extra
    return text


def _sniff(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    return None


class _Core:
    """Builds requests and reads answers. Holds no connection."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        route: Route = "direct",
        base_url: str | None = None,
        soft_id: int | None = None,
    ) -> None:
        if route not in ROUTES:
            raise ClipCloudError(f"Unknown route {route!r}. Use direct, api_market or apify.")
        key = (api_key or os.environ.get(KEY_ENV[route]) or "").strip()
        if not key:
            raise ClipCloudError(self._key_hint(route, f"No key. Pass api_key or set {KEY_ENV[route]}."))
        if route != "direct" and key.startswith("clip-"):
            raise ClipCloudError('This is a ClipCloud API key: use route="direct".')
        if route != "apify" and key.startswith("apify_api_"):
            raise ClipCloudError('This is an Apify token: use route="apify".')
        self.route: Route = route
        self._key = key
        self.soft_id = soft_id
        if route == "direct":
            self.base = (base_url or DIRECT_BASE).rstrip("/")
        elif route == "api_market":
            self.base = API_MARKET_BASE
        else:
            self.base = APIFY_BASE

    def __repr__(self) -> str:  # never show the key
        return f"{type(self).__name__}(route={self.route!r})"

    @staticmethod
    def _key_hint(route: Route, prefix: str) -> str:
        if route == "direct":
            return (
                f"{prefix} Use a ClipCloud API key (it starts with clip-). Get one free in the web panel "
                f"{PANEL_URL} or in the Telegram bot @clipcloudbot."
            )
        if route == "api_market":
            return f"{prefix} Use your api.market API key (x-api-market-key) and subscribe to ClipCloud on api.market."
        return f"{prefix} Use your Apify API token from Apify Console > Settings > API & Integrations."

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self.route == "api_market":
            headers["x-api-market-key"] = self._key
        else:
            headers["Authorization"] = f"Bearer {self._key}"
        return headers

    def _download_headers(self, url: str) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT}
        if self.route == "apify" and url.startswith(APIFY_BASE + "/"):
            headers["Authorization"] = f"Bearer {self._key}"  # the Apify token goes only to api.apify.com
        return headers

    def _failure(self, reply: _Reply, what: str) -> ClipCloudError:
        status, msg = reply.status, _error_text(reply.body)
        low = msg.lower()
        if status in (401, 403):
            return ClipCloudError(self._key_hint(self.route, f"The key was not accepted (HTTP {status}{': ' + msg if msg else ''})."))
        if self.route == "api_market" and status == 400 and "x-api-market-key" in low:
            return ClipCloudError(self._key_hint(self.route, "api.market did not accept the key."))
        if status == 400 and ("not enough" in low or "balance" in low or "free generations" in low):
            return ClipCloudError(
                "Not enough balance: the 25 free images for today are used and the paid balance is empty. "
                f"Top up in the ClipCloud web panel {PANEL_URL} or in @clipcloudbot, or wait for tomorrow's free images."
            )
        if status == 400 and "style" in low:
            return ClipCloudError(f"{_sentence(msg)} Use one of the ClipCloud style names.")
        if status == 402:
            where = "Apify" if self.route == "apify" else "api.market"
            return ClipCloudError(f"Not enough balance on your {where} account.{' ' + _sentence(msg) if msg else ''}")
        if status == 429 or status >= 500:
            return TransientError(f"{what}: the service is busy (HTTP {status}).{' ' + _sentence(msg) if msg else ''}")
        return ClipCloudError(f"{what} (HTTP {status}){': ' + _sentence(msg) if msg else '.'}")

    # ----- requests and answers -----

    def _key_check_request(self) -> _Request:
        if self.route == "direct":
            return self._balance_request()
        if self.route == "api_market":
            return _Request("GET", f"{self.base}/api/styles", 30)
        return _Request("GET", f"{APIFY_BASE}/users/me", 30)

    def _read_key_check(self, reply: _Reply) -> None:
        if reply.status != 200:
            raise self._failure(reply, "Key check failed")

    def _balance_request(self) -> _Request:
        if self.route != "direct":
            where = "your api.market dashboard" if self.route == "api_market" else "Apify Console > Billing"
            raise ClipCloudError(f"The balance is shown only for a ClipCloud API key. This route keeps it on its own site: see {where}.")
        return _Request("GET", f"{self.base}/api/users/mybalance", 30)

    def _read_balance(self, reply: _Reply) -> Balance:
        if reply.status != 200 or "balance" not in reply.body:
            raise self._failure(reply, "Could not read the balance")
        credits = float(reply.body.get("balance") or 0)
        return Balance(
            balance_credits=round(credits, 2),
            balance_usd=credits_to_usd(credits),
            free_images_left_today=int(reply.body.get("free_balance") or 0),
        )

    def _start_request(self, prompt: str, style: str, count: int, negative_prompt: str | None) -> _Request:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ClipCloudError("The prompt is empty.")
        style = normalize_style(style)
        if not style:
            raise ClipCloudError("The style is empty.")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
            raise ClipCloudError(f"count must be a whole number from 1 to {MAX_COUNT}.")
        negative = (negative_prompt or "").strip()
        body: dict[str, Any] = {"prompt": prompt, "styleName": style, "count": count}
        if self.route == "apify":
            if negative:
                body["negativePrompt"] = negative
            return _Request("POST", f"{APIFY_BASE}/acts/{APIFY_ACTOR}/runs", POST_TIMEOUT, json=body)
        if negative:
            body["negative_prompt"] = negative
        if self.route == "direct" and self.soft_id is not None:
            body["soft_id"] = self.soft_id
        return _Request("POST", f"{self.base}/api/creation", POST_TIMEOUT, json=body)

    def _read_start(self, reply: _Reply) -> tuple[str, float | None]:
        if self.route == "apify":
            run = reply.body.get("data") if isinstance(reply.body.get("data"), dict) else {}
            run_id = run.get("id") if isinstance(run, dict) else None
            if reply.status in (200, 201) and isinstance(run_id, str) and run_id:
                return run_id, None
            if reply.status == 404:
                raise ClipCloudError("The Apify actor cliplabs/clipcloud-image-generator was not found.")
            err = self._failure(reply, "Could not start the Apify run")
            if isinstance(err, TransientError):
                raise ClipCloudError(f"{err} {_MAYBE_STARTED}")
            raise err
        creation_id = reply.body.get("creation_id")
        if reply.status == 200 and reply.body.get("success") is True and isinstance(creation_id, str) and creation_id:
            usd = reply.body.get("usd")
            return creation_id, float(usd) if isinstance(usd, (int, float)) else None
        if 400 <= reply.status < 500 and reply.status != 429:
            raise self._failure(reply, "Could not start the generation")
        if self.route == "api_market" and reply.status in (429, 503):
            # The api.market proxy answers 429 or 503 before it creates anything: no generation, no charge.
            msg = _error_text(reply.body)
            raise TransientError(
                f"api.market is busy (HTTP {reply.status}). Nothing was started or charged. Try again in a minute."
                + (f" {_sentence(msg)}" if msg else "")
            )
        # 429, 5xx or an odd answer after the request arrived: a generation may exist.
        raise ClipCloudError(f"ClipCloud gave an unexpected answer to the request (HTTP {reply.status}). {_MAYBE_STARTED}")

    def _check_request(self, creation_id: str, hold: float) -> _Request:
        creation_id = (creation_id or "").strip()
        if not creation_id:
            raise ClipCloudError("The creation_id is empty. Use the creation_id the generation returned.")
        if self.route == "apify":
            seconds = int(max(0, min(hold, 60)))
            return _Request(
                "GET", f"{APIFY_BASE}/actor-runs/{quote(creation_id, safe='')}", seconds + 20, params={"waitForFinish": str(seconds)}
            )
        url = f"{self.base}/api/creation/{quote(creation_id, safe='')}"
        if self.route == "api_market" and hold > 0:
            seconds = int(min(hold, 110))
            return _Request("GET", url, seconds + 15, params={"wait": str(seconds)})
        return _Request("GET", url, 60)

    def _read_check(self, creation_id: str, reply: _Reply) -> Generation | tuple[str, str]:
        """A Generation, or (dataset id, run status) when a finished Apify run's rows must be read."""
        creation_id = creation_id.strip()
        b = reply.body
        if reply.status in (429, 502, 503, 504):
            raise TransientError(f"The service is busy (HTTP {reply.status}).")
        if self.route == "apify":
            if reply.status == 404:
                raise ClipCloudError(f"Apify run {creation_id} was not found. Use the creation_id exactly as returned.")
            run = b.get("data") if isinstance(b.get("data"), dict) else None
            if reply.status != 200 or not isinstance(run, dict) or not run.get("status"):
                raise self._failure(reply, "Could not check the Apify run")
            run_status = str(run["status"])
            if run_status in ("READY", "RUNNING", "TIMING-OUT", "ABORTING"):
                return Generation(creation_id, "running")
            return str(run.get("defaultDatasetId") or ""), run_status
        if reply.status in (401, 403):
            raise self._failure(reply, "Could not check the generation")
        if reply.status in (400, 404, 500):
            msg = _error_text(b)
            raise NotFoundError(
                f"Generation {creation_id} was not found (HTTP {reply.status}{': ' + msg if msg else ''}). "
                "Use the creation_id exactly as returned. Do not start a new generation because of this: "
                "it may still be running, try again later.",
                reply.status,
            )
        if reply.status != 200:
            raise self._failure(reply, "Could not check the generation")
        censored = int(b.get("censored") or 0)
        results = b.get("results")
        if isinstance(results, list):
            urls = [u for u in results if isinstance(u, str) and u]
            if not urls:
                return Generation(
                    creation_id, "failed", censored=censored, message=_BLOCKED if censored else "No image was made. You were not charged."
                )
            gen = Generation(creation_id, "succeeded", urls, censored)
            if isinstance(b.get("usd"), (int, float)):
                gen.cost_usd = float(b["usd"])
            if self.route == "direct":
                if isinstance(b.get("cost"), (int, float)):
                    gen.cost_credits = float(b["cost"])
                    gen.cost_usd = credits_to_usd(float(b["cost"]))
                if isinstance(b.get("free_cost"), (int, float)):
                    gen.free_images_used = int(b["free_cost"])
            if censored:
                gen.message = f"The content filter removed {censored} of the images. You were not charged for them."
            return gen
        if b.get("status") in ("in_progress", "pending", "running"):
            return Generation(creation_id, "running")
        if b.get("success") is False or b.get("status") == "failed":
            msg = _error_text(b)
            return Generation(
                creation_id,
                "failed",
                censored=censored,
                message=_BLOCKED if censored else f"{_sentence(msg or 'The images were not made')} You were not charged.",
            )
        raise TransientError("The service gave an unexpected answer.")

    def _dataset_request(self, dataset_id: str) -> _Request:
        return _Request("GET", f"{APIFY_BASE}/datasets/{quote(dataset_id, safe='')}/items", 60, params={"clean": "true", "format": "json"})

    def _read_dataset(self, creation_id: str, run_status: str, reply: _Reply | None) -> Generation:
        items: list[Any] = []
        if reply is not None:
            if reply.status in (429, 502, 503, 504):
                raise TransientError(f"Apify is busy (HTTP {reply.status}).")
            if reply.status == 200 and isinstance(reply.raw, list):
                items = reply.raw
            elif run_status == "SUCCEEDED":
                raise self._failure(reply, "Could not read the Apify results")
        urls: list[str] = []
        errors: list[str] = []
        censored = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            image = item.get("image") if isinstance(item.get("image"), dict) else {}
            if item.get("status") == "succeeded" and isinstance(image, dict) and isinstance(image.get("url"), str):
                urls.append(image["url"])
            elif item.get("status") == "failed":
                err = item.get("error") if isinstance(item.get("error"), dict) else {}
                err = cast(dict[str, Any], err)
                censored += err.get("code") == "censored"
                errors.append(_clean(err.get("message") or err.get("code") or "failed"))
        note = " ".join(dict.fromkeys(errors))
        if urls:
            return Generation(creation_id, "succeeded", urls, censored, message=note)
        return Generation(
            creation_id, "failed", censored=censored, message=note or f"The Apify run ended with status {run_status} and made no images."
        )

    def _read_download(self, url: str, response: httpx.Response) -> tuple[bytes, str]:
        if response.status_code == 404:
            raise ClipCloudError("The image link has expired (HTTP 404). Image links are temporary.")
        if response.status_code != 200:
            raise TransientError(f"HTTP {response.status_code}")
        data = response.content
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        ext = _sniff(data) or {"image/webp": "webp", "image/png": "png", "image/jpeg": "jpg"}.get(content_type)
        if not ext:
            raise ClipCloudError(f"The link did not return an image: {url}")
        return data, ext


def _hold(route: Route, left: float) -> float:
    if route == "direct":
        return 0.0
    return max(0.0, min(left, 110.0 if route == "api_market" else 60.0))


class ClipCloudClient(_Core):
    """Blocking ClipCloud client.

    Args:
        api_key: the key for the route. Defaults to the CLIPCLOUD_API_KEY, API_MARKET_KEY or APIFY_TOKEN
            environment variable.
        route: how to pay: "direct" (a ClipCloud API key, default), "api_market" or "apify".
        base_url: another ClipCloud address for the direct route, for example the mirror
            https://clipcloud-rumirror.clipai.pro.
        soft_id: optional ClipCloud developer referral id, sent on the direct route. For apps built on
            ClipCloud whose owner joined the referral program; it adds nothing to the user's price.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        route: Route = "direct",
        base_url: str | None = None,
        soft_id: int | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(api_key, route=route, base_url=base_url, soft_id=soft_id)
        # The api.market key is a plain header that a redirect would carry to another host.
        self._http = httpx.Client(transport=transport, follow_redirects=route != "api_market")
        self._sleep = sleep
        self._clock = clock

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ClipCloudClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _send(self, req: _Request) -> _Reply:
        try:
            response = self._http.request(
                req.method, req.url, headers=self._headers(), json=req.json, params=req.params, timeout=req.timeout
            )
        except httpx.HTTPError as e:
            host = req.url.split("/")[2]
            raise TransientError(f"Could not reach {host} ({type(e).__name__}).") from e
        return _reply(response)

    def check_key(self) -> None:
        """Fails with a clear error when the key is wrong. Starts nothing and costs nothing."""
        self._read_key_check(self._send(self._key_check_request()))

    def balance(self) -> Balance:
        """Balance of a ClipCloud API key (direct route only)."""
        return self._read_balance(self._send(self._balance_request()))

    def start(self, prompt: str, style: str = "HD-HQ", *, count: int = 1, negative_prompt: str | None = None) -> str:
        """Starts a generation and returns its creation_id.

        Sent once. Never call it again because it failed or was slow: use ``check`` or ``wait`` with the id.
        """
        req = self._start_request(prompt, style, count, negative_prompt)
        try:
            reply = self._send(req)
        except TransientError as e:
            raise ClipCloudError(f"The request to start the generation broke off ({e}). {_MAYBE_STARTED}") from e
        return self._read_start(reply)[0]

    def check(self, creation_id: str, hold: float = 0) -> Generation:
        """Checks a generation once. On api.market and Apify the server may hold the request up to ``hold`` seconds."""
        result = self._read_check(creation_id, self._send(self._check_request(creation_id, hold)))
        if isinstance(result, Generation):
            return result
        dataset_id, run_status = result
        reply = self._send(self._dataset_request(dataset_id)) if dataset_id else None
        return self._read_dataset(creation_id, run_status, reply)

    def wait(self, creation_id: str, seconds: float, *, first_delay: float = 0) -> Generation:
        """Checks until the generation ends or ``seconds`` pass; always checks at least once.

        Temporary errors do not end the wait. At the deadline the generation is returned with status "running".
        """
        deadline = self._clock() + max(0.0, seconds)
        note = ""
        server_errors = 0
        n = 0
        while True:
            if self.route == "direct":
                pause = min(first_delay if n == 0 else POLL_SECONDS, deadline - self._clock())
                if pause > 0:
                    self._sleep(pause)
            n += 1
            checked_at = self._clock()
            try:
                gen = self.check(creation_id, _hold(self.route, deadline - checked_at))
                note, server_errors = "", 0
            except ClipCloudError as e:
                # A 500 is often a short server error: accept a couple in a row before giving up.
                is_500 = isinstance(e, NotFoundError) and e.status == 500
                server_errors = server_errors + 1 if is_500 else 0
                short = is_500 and server_errors <= SERVER_ERRORS_ALLOWED
                if not isinstance(e, TransientError) and not short:
                    raise
                gen, note = Generation(creation_id.strip(), "running"), str(e)
            if gen.status != "running":
                return gen
            left = deadline - self._clock()
            if left <= 0:
                break
            if self.route != "direct" and self._clock() - checked_at < 5:
                self._sleep(min(10.0, left))  # no tight loop when a long-poll answered at once
            if deadline - self._clock() <= 0:
                break
        return Generation(creation_id.strip(), "running", message=note)

    def download(self, url: str) -> tuple[bytes, str]:
        """Downloads one image. Returns the bytes and the file extension (webp, png or jpg)."""
        last = ""
        for _ in range(2):
            try:
                response = self._http.get(url, headers=self._download_headers(url), timeout=60, follow_redirects=True)
                return self._read_download(url, response)
            except TransientError as e:
                last = str(e)
            except httpx.HTTPError as e:
                last = type(e).__name__
        raise ClipCloudError(f"Could not download the image ({last}).")


class AsyncClipCloudClient(_Core):
    """Async ClipCloud client with the same methods as ClipCloudClient."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        route: Route = "direct",
        base_url: str | None = None,
        soft_id: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(api_key, route=route, base_url=base_url, soft_id=soft_id)
        self._http = httpx.AsyncClient(transport=transport, follow_redirects=route != "api_market")
        self._sleep = sleep
        self._clock = clock

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncClipCloudClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _send(self, req: _Request) -> _Reply:
        try:
            response = await self._http.request(
                req.method, req.url, headers=self._headers(), json=req.json, params=req.params, timeout=req.timeout
            )
        except httpx.HTTPError as e:
            host = req.url.split("/")[2]
            raise TransientError(f"Could not reach {host} ({type(e).__name__}).") from e
        return _reply(response)

    async def check_key(self) -> None:
        self._read_key_check(await self._send(self._key_check_request()))

    async def balance(self) -> Balance:
        return self._read_balance(await self._send(self._balance_request()))

    async def start(self, prompt: str, style: str = "HD-HQ", *, count: int = 1, negative_prompt: str | None = None) -> str:
        req = self._start_request(prompt, style, count, negative_prompt)
        try:
            reply = await self._send(req)
        except TransientError as e:
            raise ClipCloudError(f"The request to start the generation broke off ({e}). {_MAYBE_STARTED}") from e
        return self._read_start(reply)[0]

    async def check(self, creation_id: str, hold: float = 0) -> Generation:
        result = self._read_check(creation_id, await self._send(self._check_request(creation_id, hold)))
        if isinstance(result, Generation):
            return result
        dataset_id, run_status = result
        reply = await self._send(self._dataset_request(dataset_id)) if dataset_id else None
        return self._read_dataset(creation_id, run_status, reply)

    async def wait(self, creation_id: str, seconds: float, *, first_delay: float = 0) -> Generation:
        deadline = self._clock() + max(0.0, seconds)
        note = ""
        server_errors = 0
        n = 0
        while True:
            if self.route == "direct":
                pause = min(first_delay if n == 0 else POLL_SECONDS, deadline - self._clock())
                if pause > 0:
                    await self._sleep(pause)
            n += 1
            checked_at = self._clock()
            try:
                gen = await self.check(creation_id, _hold(self.route, deadline - checked_at))
                note, server_errors = "", 0
            except ClipCloudError as e:
                # A 500 is often a short server error: accept a couple in a row before giving up.
                is_500 = isinstance(e, NotFoundError) and e.status == 500
                server_errors = server_errors + 1 if is_500 else 0
                short = is_500 and server_errors <= SERVER_ERRORS_ALLOWED
                if not isinstance(e, TransientError) and not short:
                    raise
                gen, note = Generation(creation_id.strip(), "running"), str(e)
            if gen.status != "running":
                return gen
            left = deadline - self._clock()
            if left <= 0:
                break
            if self.route != "direct" and self._clock() - checked_at < 5:
                await self._sleep(min(10.0, left))
            if deadline - self._clock() <= 0:
                break
        return Generation(creation_id.strip(), "running", message=note)

    async def download(self, url: str) -> tuple[bytes, str]:
        last = ""
        for _ in range(2):
            try:
                response = await self._http.get(url, headers=self._download_headers(url), timeout=60, follow_redirects=True)
                return self._read_download(url, response)
            except TransientError as e:
                last = str(e)
            except httpx.HTTPError as e:
                last = type(e).__name__
        raise ClipCloudError(f"Could not download the image ({last}).")
