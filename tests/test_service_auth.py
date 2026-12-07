"""X-AI-Service-Key 공유 키 인증 — 신뢰 origin 판정 + 인바운드 검증."""
import asyncio

import pytest
from fastapi import HTTPException

from app.core import service_auth
from app.core.config import get_settings

KEY = "k" * 64


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "ai_service_key", KEY)
    monkeypatch.setattr(s, "backend_base_url", "http://backend.internal:8081")
    monkeypatch.setattr(s, "webhook_url", "https://be.example.com/api/internal/ai/webhook")
    return s


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("http://Host:80/x", "http://host:80"),
        ("http://host/x", "http://host:80"),
        ("https://host/x", "https://host:443"),
        ("http://host:8081/a?b", "http://host:8081"),
        ("s3://bucket/key", None),
        ("/local/path.jpg", None),
        ("http://host:notaport/x", None),
    ],
)
def test_url_origin(url, origin):
    assert service_auth.url_origin(url) == origin


def test_headers_only_for_trusted_origins(settings):
    h = {"X-AI-Service-Key": KEY}
    assert service_auth.service_key_headers(
        "http://backend.internal:8081/api/internal/ai/assets/1/content") == h
    assert service_auth.service_key_headers(
        "https://be.example.com:443/api/internal/ai/webhook") == h
    # 다른 호스트·포트·스킴으로는 키를 보내지 않는다
    assert service_auth.service_key_headers("http://backend.internal:9999/x") == {}
    assert service_auth.service_key_headers("https://backend.internal:8081/x") == {}
    assert service_auth.service_key_headers("http://evil.example/x") == {}


def test_no_headers_when_key_unset(settings, monkeypatch):
    monkeypatch.setattr(settings, "ai_service_key", "")
    assert service_auth.service_key_headers("http://backend.internal:8081/x") == {}


def test_require_service_key_accepts_match(settings):
    asyncio.run(service_auth.require_service_key(KEY))


@pytest.mark.parametrize("supplied", [None, "", "wrong", KEY + "x"])
def test_require_service_key_rejects(settings, supplied):
    with pytest.raises(HTTPException) as e:
        asyncio.run(service_auth.require_service_key(supplied))
    assert e.value.status_code == 401


def test_require_service_key_open_when_unset(settings, monkeypatch):
    monkeypatch.setattr(settings, "ai_service_key", "")
    asyncio.run(service_auth.require_service_key(None))
