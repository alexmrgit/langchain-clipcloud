from __future__ import annotations

import httpx
import pytest

from langchain_clipcloud import AsyncClipCloudClient, ClipCloudClient, ClipCloudError, TransientError

from .fakes import WEBP, FakeClock, FakeServer, ok


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def client(server: FakeServer, clock: FakeClock, route: str = "direct", key: str = "clip-test", **kw: object) -> ClipCloudClient:
    return ClipCloudClient(key, route=route, transport=server.transport(), sleep=clock.sleep, clock=clock, **kw)  # type: ignore[arg-type]


def aclient(server: FakeServer, clock: FakeClock, route: str = "direct", key: str = "clip-test") -> AsyncClipCloudClient:
    return AsyncClipCloudClient(key, route=route, transport=server.async_transport(), sleep=clock.asleep, clock=clock)  # type: ignore[arg-type]


# ----- keys and routes -----


def test_key_comes_from_the_route_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIPCLOUD_API_KEY", "clip-env")
    monkeypatch.setenv("API_MARKET_KEY", "market-env")
    assert ClipCloudClient()._headers()["Authorization"] == "Bearer clip-env"
    assert ClipCloudClient(route="api_market")._headers()["x-api-market-key"] == "market-env"


def test_missing_or_misplaced_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLIPCLOUD_API_KEY", raising=False)
    with pytest.raises(ClipCloudError, match="CLIPCLOUD_API_KEY"):
        ClipCloudClient()
    with pytest.raises(ClipCloudError, match='route="direct"'):
        ClipCloudClient("clip-abc", route="api_market")
    with pytest.raises(ClipCloudError, match='route="apify"'):
        ClipCloudClient("apify_api_abc")
    with pytest.raises(ClipCloudError, match="Unknown route"):
        ClipCloudClient("x", route="paypal")  # type: ignore[arg-type]


def test_repr_hides_the_key() -> None:
    assert "clip-secret" not in repr(ClipCloudClient("clip-secret"))


def test_key_checks_are_free_on_every_route(server: FakeServer, clock: FakeClock) -> None:
    server.on(lambda r: ok({"balance": 1, "free_balance": 25} if r.url.path.endswith("mybalance") else {"styles": [], "data": {}}))
    client(server, clock).check_key()
    client(server, clock, "api_market", "market-key").check_key()
    client(server, clock, "apify", "apify_api_token").check_key()
    assert [str(r.url) for r in server.requests] == [
        "https://clipcloud.clipai.pro/api/users/mybalance",
        "https://prod.api.market/api/v1/cliplabs/clipcloud/api/styles",
        "https://api.apify.com/v2/users/me",
    ]
    assert server.requests[1].headers["x-api-market-key"] == "market-key"
    assert "authorization" not in server.requests[1].headers
    assert server.requests[2].headers["authorization"] == "Bearer apify_api_token"


def test_wrong_keys_give_hints(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"message": "Invalid API Key"}, 401))
    with pytest.raises(ClipCloudError, match=r"not accepted \(HTTP 401: Invalid API Key\).*clip-"):
        client(server, clock).check_key()
    server.queue(ok({"message": "Missing or invalid x-api-market-key header"}, 400))
    with pytest.raises(ClipCloudError, match=r"api\.market did not accept the key"):
        client(server, clock, "api_market", "k").check_key()


def test_balance(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "balance": 103541.5, "free_balance": 25}))
    b = client(server, clock).balance()
    assert (b.balance_credits, b.balance_usd, b.free_images_left_today) == (103541.5, 258.8538, 25)
    with pytest.raises(ClipCloudError, match=r"api\.market dashboard"):
        client(server, clock, "api_market", "k").balance()


# ----- start -----


def test_direct_start_sends_one_post_without_soft_id(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "creation_id": "c-1"}))
    assert client(server, clock).start(" A fox ", "hd-hq", count=2, negative_prompt="text") == "c-1"
    req = server.requests[0]
    assert (req.method, str(req.url)) == ("POST", "https://clipcloud.clipai.pro/api/creation")
    assert server.bodies()[0] == {"prompt": "A fox", "styleName": "HD-HQ", "count": 2, "negative_prompt": "text"}
    assert req.headers["user-agent"].startswith("langchain-clipcloud/")
    assert req.headers["content-type"] == "application/json"


def test_soft_id_only_when_set_and_only_direct(server: FakeServer, clock: FakeClock) -> None:
    server.on(lambda r: ok({"success": True, "creation_id": "c-1"}))
    client(server, clock, soft_id=1742).start("A fox")
    client(server, clock, "api_market", "k", soft_id=1742).start("A fox")
    assert server.bodies()[0]["soft_id"] == 1742
    assert "soft_id" not in server.bodies()[1]


def test_mirror_base_url(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "creation_id": "c-1"}))
    client(server, clock, base_url="https://clipcloud-rumirror.clipai.pro/").start("A fox")
    assert str(server.requests[0].url) == "https://clipcloud-rumirror.clipai.pro/api/creation"


def test_api_market_busy_proxy_charged_nothing(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"message": "Service is busy, try again later"}, 503))
    with pytest.raises(TransientError, match="Nothing was started or charged") as info:
        client(server, clock, "api_market", "k").start("A fox")
    assert "may have started" not in str(info.value)
    assert len(server.requests) == 1


def test_api_market_key_never_follows_a_redirect(server: FakeServer, clock: FakeClock) -> None:
    server.on(
        lambda r: httpx.Response(302, headers={"location": "https://elsewhere.example/x"}) if r.url.host != "elsewhere.example" else ok({})
    )
    with pytest.raises(ClipCloudError):
        client(server, clock, "api_market", "k").start("A fox")
    assert [r.url.host for r in server.requests] == ["prod.api.market"]


def test_apify_start_uses_actor_input(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"data": {"id": "run-1", "defaultDatasetId": "ds-1"}}, 201))
    assert client(server, clock, "apify", "apify_api_t").start("A fox", "anime", count=3, negative_prompt="text") == "run-1"
    assert str(server.requests[0].url) == "https://api.apify.com/v2/acts/cliplabs~clipcloud-image-generator/runs"
    assert server.bodies()[0] == {"prompt": "A fox", "styleName": "anime", "count": 3, "negativePrompt": "text"}


def test_broken_post_is_never_retried(server: FakeServer, clock: FakeClock) -> None:
    server.queue(httpx.ReadTimeout("slow"))
    with pytest.raises(ClipCloudError, match="may have started anyway"):
        client(server, clock).start("A fox")
    server.queue(ok("Bad Gateway", 502))
    with pytest.raises(ClipCloudError, match=r"HTTP 502.*may have started"):
        client(server, clock).start("A fox")
    assert len(server.requests) == 2


def test_no_balance(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": False, "message": "Error! Not enough free generations left"}, 400))
    with pytest.raises(ClipCloudError, match=r"Not enough balance.*clipcloud.cliplabs.top/panel"):
        client(server, clock).start("A fox")


@pytest.mark.parametrize("prompt,count", [("  ", 1), ("x", 0), ("x", 11), ("x", True)])
def test_bad_input_is_caught_before_sending(server: FakeServer, clock: FakeClock, prompt: str, count: int) -> None:
    with pytest.raises(ClipCloudError):
        client(server, clock).start(prompt, count=count)
    assert server.requests == []


# ----- check -----


def test_direct_check_states(server: FakeServer, clock: FakeClock) -> None:
    c = client(server, clock)
    server.queue(ok({"success": True, "status": "in_progress"}))
    assert c.check("c-1").status == "running"
    server.queue(ok({"success": True, "results": ["https://img/1.webp", "https://img/2.webp"], "cost": 3.8, "censored": 1}))
    gen = c.check("c-1")
    assert (gen.status, gen.image_urls, gen.cost_credits, gen.cost_usd, gen.censored) == (
        "succeeded",
        ["https://img/1.webp", "https://img/2.webp"],
        3.8,
        0.0095,
        1,
    )
    assert "removed 1 of the images" in gen.message
    server.queue(ok({"success": True, "results": ["https://img/1.webp"], "free_cost": 1}))
    gen = c.check("c-1")
    assert (gen.free_images_used, gen.cost_usd) == (1, None)


def test_all_blocked_is_failed_without_charge(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": False, "message": "Error! All images was censored.", "censored": 2}))
    gen = client(server, clock).check("c-1")
    assert gen.status == "failed" and gen.censored == 2 and "not charged" in gen.message


def test_unknown_id_and_busy_server(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"message": "Internal Server Error"}, 500))
    with pytest.raises(ClipCloudError, match=r"was not found \(HTTP 500"):
        client(server, clock).check("nope")
    server.queue(ok({}, 503))
    with pytest.raises(TransientError):
        client(server, clock).check("c-1")
    with pytest.raises(ClipCloudError, match="empty"):
        client(server, clock).check(" ")


def test_api_market_long_poll(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "status": "succeeded", "results": ["https://img/1.webp"], "usd": 0.008}))
    gen = client(server, clock, "api_market", "k").check("m-1", hold=300)
    assert gen.cost_usd == 0.008 and gen.cost_credits is None
    assert server.requests[0].url.params["wait"] == "110"
    assert server.requests[0].extensions["timeout"]["read"] == 125


def test_apify_run_and_rows(server: FakeServer, clock: FakeClock) -> None:
    c = client(server, clock, "apify", "apify_api_t")
    server.queue(ok({"data": {"status": "RUNNING"}}))
    assert c.check("run-1", hold=45).status == "running"
    assert server.requests[0].url.params["waitForFinish"] == "45"

    rows = [
        {"status": "succeeded", "image": {"url": "https://api.apify.com/v2/key-value-stores/s/records/image-01.webp"}},
        {"status": "failed", "error": {"code": "censored", "message": "The content filter blocked this image."}},
    ]
    server.on(lambda r: ok({"data": {"status": "SUCCEEDED", "defaultDatasetId": "ds-1"}}) if "actor-runs" in r.url.path else ok(rows))
    gen = c.check("run-1")
    assert gen.status == "succeeded" and gen.censored == 1 and len(gen.image_urls) == 1
    assert server.requests[-1].url.path == "/v2/datasets/ds-1/items"

    failed = [{"status": "failed", "error": {"code": "charge_limit", "message": "The maximum cost of the run is too low."}}]
    server.on(lambda r: ok({"data": {"status": "FAILED", "defaultDatasetId": "ds-1"}}) if "actor-runs" in r.url.path else ok(failed))
    gen = c.check("run-1")
    assert gen.status == "failed" and gen.message == "The maximum cost of the run is too low."


# ----- wait -----


def test_direct_wait_rhythm_through_a_temporary_error(server: FakeServer, clock: FakeClock) -> None:
    server.queue(
        ok({"success": True, "status": "in_progress"}),
        ok({}, 503),
        ok({"success": True, "results": ["https://img/1.webp"], "cost": 1.9}),
    )
    gen = client(server, clock).wait("c-1", 480, first_delay=15)
    assert gen.status == "succeeded"
    assert clock.sleeps == [15, 30, 30]


def test_wait_ends_as_running_with_the_last_note(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({}, 503))
    gen = client(server, clock).wait("c-1", 30)
    assert gen.status == "running" and "HTTP 503" in gen.message
    assert len(server.requests) == 2


def test_zero_wait_checks_once(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"success": True, "status": "in_progress"}))
    assert client(server, clock, "api_market", "k").wait("m-1", 0).status == "running"
    assert len(server.requests) == 1


def test_api_market_wait_holds_and_does_not_spin(server: FakeServer, clock: FakeClock) -> None:
    def held(_: httpx.Request) -> httpx.Response:
        clock.now += 110
        return ok({"success": True, "status": "in_progress"})

    server.on(held)
    client(server, clock, "api_market", "k").wait("m-1", 300)
    assert [r.url.params["wait"] for r in server.requests] == ["110", "110", "80"]

    server.requests.clear()
    server.on(lambda r: ok({"success": True, "status": "in_progress"}))
    client(server, clock, "api_market", "k").wait("m-1", 60)
    assert len(server.requests) <= 7


def test_short_server_error_does_not_end_the_wait(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({}, 500), ok({}, 500), ok({"success": True, "results": ["https://img/1.webp"]}))
    assert client(server, clock).wait("c-1", 120).status == "succeeded"


def test_bad_id_ends_the_wait_at_once(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({"message": "Invalid id"}, 400))
    with pytest.raises(ClipCloudError, match="HTTP 400"):
        client(server, clock).wait("c-1", 120)
    assert len(server.requests) == 1


def test_hard_error_ends_the_wait(server: FakeServer, clock: FakeClock) -> None:
    server.queue(ok({}, 500))
    with pytest.raises(ClipCloudError, match="was not found"):
        client(server, clock).wait("c-1", 60)


# ----- download -----


def test_apify_token_goes_only_to_apify(server: FakeServer, clock: FakeClock) -> None:
    server.on(lambda r: httpx.Response(200, content=WEBP))
    c = client(server, clock, "apify", "apify_api_t")
    assert c.download("https://api.apify.com/v2/key-value-stores/s/records/image-01.webp") == (WEBP, "webp")
    c.download("https://api.apify.com.evil.example/x.webp")
    client(server, clock).download("https://clipcloud.clipai.pro/images/x.webp")
    assert server.requests[0].headers["authorization"] == "Bearer apify_api_t"
    assert "authorization" not in server.requests[1].headers
    assert "authorization" not in server.requests[2].headers


def test_download_errors(server: FakeServer, clock: FakeClock) -> None:
    server.queue(httpx.Response(404, text="gone"))
    with pytest.raises(ClipCloudError, match="expired"):
        client(server, clock).download("https://img/1.webp")
    server.queue(httpx.ConnectError("reset"), httpx.Response(200, content=WEBP))
    assert client(server, clock).download("https://img/1.webp")[1] == "webp"
    server.queue(httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"}))
    with pytest.raises(ClipCloudError, match="did not return an image"):
        client(server, clock).download("https://img/1.webp")


# ----- async -----


async def test_async_client_flow(server: FakeServer, clock: FakeClock) -> None:
    server.on(
        lambda r: (
            ok({"success": True, "creation_id": "c-1"})
            if r.method == "POST"
            else ok({"success": True, "results": ["https://img/1.webp"], "cost": 0.2})
            if r.url.path.startswith("/api/creation/")
            else httpx.Response(200, content=WEBP)
        )
    )
    async with aclient(server, clock) as c:
        cid = await c.start("A fox", "lowquality")
        gen = await c.wait(cid, 120, first_delay=15)
        data, ext = await c.download(gen.image_urls[0])
    assert (gen.status, gen.cost_credits, ext, data) == ("succeeded", 0.2, "webp", WEBP)
    assert clock.sleeps == [15]


async def test_async_broken_post_is_not_retried(server: FakeServer, clock: FakeClock) -> None:
    server.queue(httpx.ReadError("reset"))
    async with aclient(server, clock) as c:
        with pytest.raises(ClipCloudError, match="may have started"):
            await c.start("A fox")
    assert len(server.requests) == 1
