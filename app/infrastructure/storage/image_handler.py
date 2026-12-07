import asyncio
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import httpx
import numpy as np

from app.core.exceptions import MetARoundBaseError

_S3_SCHEME = "s3://"
# 일반 http(s) 이미지 다운로드 상한 — 원본 사진(HEIC/JPEG) 여유치.
_MAX_HTTP_IMAGE_BYTES = 50 * 1024 * 1024

# HEIC(아이폰 기본 포맷)는 OpenCV 가 디코드하지 못하므로 PIL+pillow-heif 로 폴백한다.
# import 시 1회 등록해 PIL 이 HEIF/HEIC 를 인식하게 한다.
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pillow-heif 미설치 환경에서도 jpg/png 는 동작
    pass


class ImageLoadError(MetARoundBaseError):
    pass


class ImageHandler:
    """이미지 핸들러. 로컬 파일 경로·S3·일반 http(s) URL 을 지원한다.

    - ``s3://bucket/key``
    - ``https://bucket.s3.region.amazonaws.com/key`` (virtual-hosted-style)
    - ``https://s3.region.amazonaws.com/bucket/key`` (path-style)
    - 일반 ``http(s)://`` URL — BE ``/api/internal/ai/assets/{id}/content`` 원본 사진.
      ``headers_for(url)`` 가 주는 헤더(인증 키)를 붙이고, 리다이렉트는 따르지 않는다
      (키가 다른 호스트로 새는 것 방지).
    - 로컬 파일 경로 (하위호환)

    디코드는 OpenCV 우선, 실패 시 PIL(+pillow-heif)로 폴백해 HEIC 도 처리한다.
    I/O는 스레드 풀로 오프로드한다. S3 클라이언트는 처음 S3 경로를 만났을 때
    지연 생성하므로, 로컬 경로만 쓰는 환경(CI 등)에서는 AWS 자격증명이 필요 없다.
    """

    def __init__(
        self,
        s3_client: Any = None,
        headers_for: Callable[[str], dict[str, str]] | None = None,
        http_transport: httpx.BaseTransport | None = None,
        http_timeout: float = 30.0,
    ) -> None:
        self._s3_client = s3_client
        self._headers_for = headers_for
        self._http_transport = http_transport  # 테스트 주입용 (MockTransport)
        self._http_timeout = http_timeout

    async def load(self, path: str) -> np.ndarray:
        return await asyncio.to_thread(self._load_sync, path)

    async def save(self, image: np.ndarray, path: str) -> str:
        return await asyncio.to_thread(self._save_sync, image, path)

    # ── 동기 구현 (스레드 풀에서 실행) ─────────────────────────────────

    def _load_sync(self, path: str) -> np.ndarray:
        s3_loc = self._parse_s3_location(path)
        if s3_loc is not None:
            data = self._fetch_s3(path, *s3_loc)
        elif path.startswith(("http://", "https://")):
            data = self._fetch_http(path)
        else:
            data = self._read_local(path)
        return self._decode(data, path)

    def _read_local(self, path: str) -> bytes:
        try:
            return Path(path).read_bytes()
        except Exception as e:
            raise ImageLoadError(f"이미지를 읽을 수 없습니다: {path}") from e

    def _fetch_s3(self, src: str, bucket: str, key: str) -> bytes:
        if not bucket or not key:
            raise ImageLoadError(f"잘못된 S3 위치: {src}")
        try:
            obj = self._get_s3_client().get_object(Bucket=bucket, Key=key)
            return obj["Body"].read()
        except Exception as e:
            raise ImageLoadError(f"S3 객체를 가져올 수 없습니다: {src}") from e

    def _fetch_http(self, url: str) -> bytes:
        headers = self._headers_for(url) if self._headers_for else {}
        try:
            with httpx.Client(
                timeout=self._http_timeout,
                transport=self._http_transport,
                follow_redirects=False,
            ) as client, client.stream("GET", url, headers=headers) as resp:
                if resp.status_code != 200:
                    raise ImageLoadError(
                        f"이미지 URL 응답 오류 (HTTP {resp.status_code}): {url}"
                    )
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > _MAX_HTTP_IMAGE_BYTES:
                        raise ImageLoadError(f"이미지가 너무 큽니다 (>50MB): {url}")
                return bytes(buf)
        except httpx.HTTPError as e:
            raise ImageLoadError(f"이미지 URL 을 가져올 수 없습니다: {url}") from e

    def _decode(self, data: bytes, src: str) -> np.ndarray:
        """bytes → RGB uint8 ndarray. OpenCV 우선, 실패 시 PIL(HEIC 등) 폴백."""
        buf = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # HEIC 등 OpenCV 미지원 포맷 → PIL 폴백 (반환은 이미 RGB)
        try:
            from PIL import Image

            pil = Image.open(io.BytesIO(data)).convert("RGB")
            return np.asarray(pil)
        except Exception as e:
            raise ImageLoadError(f"이미지를 디코드할 수 없습니다: {src}") from e

    @staticmethod
    def _parse_s3_location(path: str) -> tuple[str, str] | None:
        """s3:// 또는 https S3 URL → (bucket, key). S3 아니면 None."""
        parsed = urlparse(path)
        if parsed.scheme == "s3":
            return parsed.netloc, parsed.path.lstrip("/")
        if parsed.scheme in ("http", "https") and ".amazonaws.com" in parsed.netloc:
            host = parsed.netloc
            key_path = unquote(parsed.path.lstrip("/"))
            # path-style: s3.region.amazonaws.com/bucket/key
            if host.startswith("s3.") or host.startswith("s3-"):
                parts = key_path.split("/", 1)
                if len(parts) == 2 and parts[0]:
                    return parts[0], parts[1]
                return None
            # virtual-hosted-style: bucket.s3(.region).amazonaws.com/key
            for marker in (".s3.", ".s3-"):
                idx = host.find(marker)
                if idx > 0:
                    return host[:idx], key_path
            return None
        return None

    def _get_s3_client(self) -> Any:
        if self._s3_client is None:
            import boto3
            from botocore import UNSIGNED
            from botocore.config import Config

            session = boto3.session.Session()
            if session.get_credentials() is None:
                # 자격증명 없음(로컬/CI) → public-read 버킷에 익명 접근.
                # 프로덕션은 IAM 롤/환경변수로 자격증명이 잡혀 서명 요청을 쓴다.
                self._s3_client = boto3.client(
                    "s3", config=Config(signature_version=UNSIGNED)
                )
            else:
                self._s3_client = boto3.client("s3")
        return self._s3_client

    def _save_sync(self, image: np.ndarray, path: str) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        success = cv2.imwrite(str(target), bgr)
        if not success:
            raise ImageLoadError(f"이미지 저장 실패: {path}")
        return str(target)
