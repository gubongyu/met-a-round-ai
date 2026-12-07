"""ImageHandler 단위 테스트 — 로컬 경로(하위호환) + S3 풀 URI 로딩."""
import asyncio
import io
import os
import sys

import cv2
import httpx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.infrastructure.storage.image_handler import ImageHandler, ImageLoadError


def _bgr_sample() -> np.ndarray:
    """채널별로 값이 다른 결정적 BGR 이미지 (RGB 변환 검증용)."""
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    img[..., 0] = 10   # B
    img[..., 1] = 120  # G
    img[..., 2] = 240  # R
    return img


class _FakeS3:
    """boto3 s3 client 의 get_object 만 흉내내는 가짜."""

    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self._objects = objects
        self.calls: list[tuple[str, str]] = []

    def get_object(self, Bucket: str, Key: str):  # noqa: N803 (boto3 시그니처)
        self.calls.append((Bucket, Key))
        if (Bucket, Key) not in self._objects:
            raise KeyError(f"NoSuchKey: {Bucket}/{Key}")
        return {"Body": io.BytesIO(self._objects[(Bucket, Key)])}


class TestLocalLoading:
    def test_load_local_png_returns_rgb(self, tmp_path):
        bgr = _bgr_sample()
        p = tmp_path / "room.png"
        assert cv2.imwrite(str(p), bgr)

        out = asyncio.run(ImageHandler().load(str(p)))

        assert out.shape == bgr.shape
        assert out.dtype == np.uint8
        # 로드 결과는 RGB → R 채널(index 0)이 원본 BGR 의 R(240)
        assert out[0, 0, 0] == 240
        assert out[0, 0, 2] == 10

    def test_load_local_missing_raises(self, tmp_path):
        with pytest.raises(ImageLoadError):
            asyncio.run(ImageHandler().load(str(tmp_path / "nope.png")))


class TestS3Loading:
    def test_load_s3_uri_returns_rgb(self):
        bgr = _bgr_sample()
        ok, buf = cv2.imencode(".png", bgr)
        assert ok
        fake = _FakeS3({("my-bucket", "rooms/abc/img_001.png"): buf.tobytes()})

        handler = ImageHandler(s3_client=fake)
        out = asyncio.run(handler.load("s3://my-bucket/rooms/abc/img_001.png"))

        assert fake.calls == [("my-bucket", "rooms/abc/img_001.png")]
        expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        assert np.array_equal(out, expected)

    def test_load_s3_missing_object_raises(self):
        fake = _FakeS3({})
        handler = ImageHandler(s3_client=fake)
        with pytest.raises(ImageLoadError):
            asyncio.run(handler.load("s3://my-bucket/missing.png"))

    def test_load_s3_undecodable_bytes_raises(self):
        fake = _FakeS3({("b", "broken.png"): b"not-an-image"})
        handler = ImageHandler(s3_client=fake)
        with pytest.raises(ImageLoadError):
            asyncio.run(handler.load("s3://b/broken.png"))


class TestHttpsS3Loading:
    """클라이언트가 실제로 보내는 https 가상호스트/경로 스타일 S3 URL."""

    def _png_bytes(self) -> bytes:
        ok, buf = cv2.imencode(".png", _bgr_sample())
        assert ok
        return buf.tobytes()

    def test_virtual_hosted_style(self):
        # https://bucket.s3.region.amazonaws.com/key  (클라이언트가 보낸 실제 형식)
        fake = _FakeS3({("example-bucket", "IMG_3979.jpg"): self._png_bytes()})
        handler = ImageHandler(s3_client=fake)
        out = asyncio.run(
            handler.load(
                "https://example-bucket.s3.ap-southeast-2.amazonaws.com/IMG_3979.jpg"
            )
        )
        assert fake.calls == [("example-bucket", "IMG_3979.jpg")]
        assert out.shape == (8, 12, 3)

    def test_virtual_hosted_style_no_region(self):
        # https://bucket.s3.amazonaws.com/key
        fake = _FakeS3({("mybucket", "a/b/c.png"): self._png_bytes()})
        handler = ImageHandler(s3_client=fake)
        out = asyncio.run(handler.load("https://mybucket.s3.amazonaws.com/a/b/c.png"))
        assert fake.calls == [("mybucket", "a/b/c.png")]
        assert out.dtype == np.uint8

    def test_path_style(self):
        # https://s3.region.amazonaws.com/bucket/key
        fake = _FakeS3({("mybucket", "rooms/x.png"): self._png_bytes()})
        handler = ImageHandler(s3_client=fake)
        out = asyncio.run(
            handler.load("https://s3.ap-northeast-2.amazonaws.com/mybucket/rooms/x.png")
        )
        assert fake.calls == [("mybucket", "rooms/x.png")]
        assert out.shape == (8, 12, 3)

    def test_url_encoded_key_is_decoded(self):
        fake = _FakeS3({("b", "my room/IMG 1.png"): self._png_bytes()})
        handler = ImageHandler(s3_client=fake)
        asyncio.run(handler.load("https://b.s3.amazonaws.com/my%20room/IMG%201.png"))
        assert fake.calls == [("b", "my room/IMG 1.png")]

    def test_non_s3_https_url_does_not_use_s3(self):
        # S3 아닌 일반 URL 은 boto3 가 아니라 http 다운로드 경로로 간다
        fake = _FakeS3({})
        handler = ImageHandler(
            s3_client=fake, http_transport=httpx.MockTransport(lambda r: httpx.Response(404))
        )
        with pytest.raises(ImageLoadError):
            asyncio.run(handler.load("https://images.example.com/photo-123"))
        assert fake.calls == []


class TestHttpLoad:
    """BE /api/internal/ai/assets/{id}/content 같은 일반 http(s) URL 다운로드."""

    URL = "http://be.local:8081/api/internal/ai/assets/7/content"

    def _png_bytes(self) -> bytes:
        ok, buf = cv2.imencode(".png", _bgr_sample())
        assert ok
        return buf.tobytes()

    def test_downloads_and_decodes_with_headers(self):
        seen = []

        def handler_fn(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("X-AI-Service-Key")))
            return httpx.Response(200, content=self._png_bytes())

        handler = ImageHandler(
            headers_for=lambda url: {"X-AI-Service-Key": "k" * 32},
            http_transport=httpx.MockTransport(handler_fn),
        )
        out = asyncio.run(handler.load(self.URL))
        assert seen == [(self.URL, "k" * 32)]
        assert out.shape == (8, 12, 3)
        assert tuple(out[0, 0]) == (240, 120, 10)  # BGR → RGB

    def test_non_200_raises(self):
        handler = ImageHandler(
            http_transport=httpx.MockTransport(lambda r: httpx.Response(401))
        )
        with pytest.raises(ImageLoadError, match="HTTP 401"):
            asyncio.run(handler.load(self.URL))

    def test_redirect_not_followed(self):
        # 리다이렉트를 따라가면 인증 키가 다른 호스트로 샐 수 있다 → 실패로 처리
        calls = []

        def handler_fn(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(302, headers={"Location": "http://evil.example/x"})

        handler = ImageHandler(http_transport=httpx.MockTransport(handler_fn))
        with pytest.raises(ImageLoadError, match="HTTP 302"):
            asyncio.run(handler.load(self.URL))
        assert calls == [self.URL]

    def test_oversized_body_raises(self, monkeypatch):
        import app.infrastructure.storage.image_handler as mod

        monkeypatch.setattr(mod, "_MAX_HTTP_IMAGE_BYTES", 10)
        handler = ImageHandler(
            http_transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * 11))
        )
        with pytest.raises(ImageLoadError, match="너무 큽니다"):
            asyncio.run(handler.load(self.URL))

    def test_transport_error_raises(self):
        def handler_fn(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        handler = ImageHandler(http_transport=httpx.MockTransport(handler_fn))
        with pytest.raises(ImageLoadError):
            asyncio.run(handler.load(self.URL))


class TestS3ClientCredentials:
    """자격증명 유무에 따른 S3 클라이언트 생성 — public 버킷 익명 폴백."""

    def test_unsigned_client_when_no_credentials(self, monkeypatch):
        import boto3
        from botocore import UNSIGNED

        # 자격증명이 전혀 없는 환경(로컬/CI)을 흉내
        monkeypatch.setattr(
            boto3.session.Session, "get_credentials", lambda self: None
        )
        client = ImageHandler()._get_s3_client()
        assert client.meta.config.signature_version == UNSIGNED

    def test_signed_client_when_credentials_present(self, monkeypatch):
        import boto3
        from botocore import UNSIGNED

        monkeypatch.setattr(
            boto3.session.Session, "get_credentials", lambda self: object()
        )
        client = ImageHandler()._get_s3_client()
        # 서명 사용 → UNSIGNED 가 아니어야 한다
        assert client.meta.config.signature_version != UNSIGNED


class TestHeicLoading:
    """아이폰 HEIC 포맷 — OpenCV 미지원, pillow-heif 로 디코드."""

    def _heic_bytes(self) -> bytes:
        import pillow_heif
        from PIL import Image

        pillow_heif.register_heif_opener()
        img = Image.new("RGB", (12, 8), (240, 120, 10))  # RGB
        buf = io.BytesIO()
        img.save(buf, format="HEIF")
        return buf.getvalue()

    def test_load_heic_from_s3(self):
        fake = _FakeS3({("b", "IMG.HEIC"): self._heic_bytes()})
        handler = ImageHandler(s3_client=fake)
        out = asyncio.run(handler.load("s3://b/IMG.HEIC"))
        assert out.shape == (8, 12, 3)
        assert out.dtype == np.uint8
        # RGB 순서 확인 (R 채널이 240)
        assert out[0, 0, 0] == 240

    def test_load_heic_local(self, tmp_path):
        p = tmp_path / "IMG.HEIC"
        p.write_bytes(self._heic_bytes())
        out = asyncio.run(ImageHandler().load(str(p)))
        assert out.shape == (8, 12, 3)
        assert out[0, 0, 0] == 240
