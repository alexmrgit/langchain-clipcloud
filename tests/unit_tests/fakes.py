"""A tiny fake ClipCloud server on httpx.MockTransport, and a fake clock."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "

Answer = httpx.Response | Exception
Handler = Callable[[httpx.Request], Answer]


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.handler: Handler = lambda req: AssertionError(f"unexpected {req.method} {req.url}")

    def on(self, handler: Handler) -> None:
        self.handler = handler

    def queue(self, *answers: Answer) -> None:
        state = {"i": 0}

        def next_answer(_: httpx.Request) -> Answer:
            i = min(state["i"], len(answers) - 1)
            state["i"] += 1
            return answers[i]

        self.handler = next_answer

    def _answer(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        answer = self.handler(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._answer)

    def async_transport(self) -> httpx.MockTransport:
        async def handle(request: httpx.Request) -> httpx.Response:
            return self._answer(request)

        return httpx.MockTransport(handle)

    def bodies(self) -> list[Any]:
        return [json.loads(r.content) if r.content else None for r in self.requests]


def ok(body: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=body)


class FakeClock:
    """Time moves only when the code sleeps, so waits run instantly."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def asleep(self, seconds: float) -> None:
        self.sleep(seconds)
