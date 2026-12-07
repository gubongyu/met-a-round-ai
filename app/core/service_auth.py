"""BE ↔ AI 서버 간 공유 키 인증 (`X-AI-Service-Key`).

- 인바운드: BE `AiServerClient` 가 모든 요청에 헤더를 붙인다 → `/api/v1/**` 에서 검증.
- 아웃바운드: BE `/api/internal/ai/**`(webhook·원본 사진)는 같은 헤더를 요구한다.
  키 유출을 막기 위해 **신뢰 origin**(BACKEND_BASE_URL · WEBHOOK_URL)으로 가는 요청에만 붙인다.

`AI_SERVICE_KEY` 가 비어 있으면 인증 OFF (로컬/CI) — 기존 동작 유지.
"""
import hmac
from urllib.parse import urlsplit

from fastapi import Header, HTTPException

from app.core.config import get_settings

SERVICE_KEY_HEADER = "X-AI-Service-Key"
_DEFAULT_PORTS = {"http": 80, "https": 443}


def url_origin(url: str) -> str | None:
    """URL → 정규화 origin(`scheme://host:port`). http(s) 가 아니면 None."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    return f"{scheme}://{parts.hostname.lower()}:{port or _DEFAULT_PORTS[scheme]}"


def trusted_origins() -> set[str]:
    settings = get_settings()
    origins = {url_origin(u) for u in (settings.backend_base_url, settings.webhook_url) if u}
    return {o for o in origins if o}


def service_key_headers(url: str) -> dict[str, str]:
    """url 이 신뢰 origin 이면 인증 헤더, 아니면 빈 dict."""
    key = get_settings().ai_service_key
    if not key or url_origin(url) not in trusted_origins():
        return {}
    return {SERVICE_KEY_HEADER: key}


async def require_service_key(
    x_ai_service_key: str | None = Header(None, alias=SERVICE_KEY_HEADER),
) -> None:
    """FastAPI 의존성 — 키가 설정돼 있으면 헤더 일치를 요구한다 (상수시간 비교)."""
    expected = get_settings().ai_service_key
    if not expected:
        return
    if x_ai_service_key is None or not hmac.compare_digest(
        x_ai_service_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="AI 서비스 인증에 실패했습니다.")
