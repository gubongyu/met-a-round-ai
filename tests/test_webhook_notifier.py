import httpx

from app.infrastructure.webhook.client import HttpWebhookNotifier

URL = "https://be.example.com/api/webhook"
PAYLOAD = {"aiRoomId": "x", "status": "SUCCESS", "roomDataJson": None,
           "modelUrl": None, "fileSizeMb": None, "format": None}


async def test_posts_payload_as_json():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["content-type"], request.content))
        return httpx.Response(200)

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)
    assert len(seen) == 1
    url, ctype, body = seen[0]
    assert url == URL and ctype.startswith("application/json")
    assert b'"SUCCESS"' in body


async def test_retries_on_5xx_then_succeeds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500) if len(calls) < 3 else httpx.Response(200)

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)
    assert len(calls) == 3


async def test_swallows_final_failure():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused")

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)  # 예외 없이 반환해야 한다
    assert len(calls) == 3


async def test_skips_when_url_empty():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200)

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify("", PAYLOAD)
    assert calls == []


async def test_sends_headers_from_headers_for():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("X-AI-Service-Key"))
        return httpx.Response(204)

    notifier = HttpWebhookNotifier(
        transport=httpx.MockTransport(handler), backoff_base=0.0,
        headers_for=lambda url: {"X-AI-Service-Key": "secret"} if url == URL else {},
    )
    await notifier.notify(URL, PAYLOAD)
    await notifier.notify("https://other.example.com/hook", PAYLOAD)
    assert seen == ["secret", None]
