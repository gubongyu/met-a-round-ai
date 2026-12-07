"""
Observability Harness
  각 AI Strategy의 실행 시간(latency), GPU 메모리, 추론 정보를
  표준화된 JSON 포맷으로 기록한다.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from functools import wraps
from logging.handlers import RotatingFileHandler
from typing import Any

import json


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("metaround.ai")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


_logger = _build_logger()

# 파일 핸들러는 프로세스당 한 번만 부착한다 (reload/재호출 시 중복 방지).
_file_handler_attached = False

# 파일로 로그를 남길 로거들 — 앱 관측 로그(metaround.ai) + uvicorn 요청/에러
# traceback. 처리되지 않은 요청 예외(500)와 startup 실패는 uvicorn.error 가,
# 액세스 로그는 uvicorn.access 가 낸다. 부모 uvicorn 로거는 넣지 않는다 —
# uvicorn.error 가 부모로 전파되므로 둘 다 붙이면 파일에 중복 기록된다.
_FILE_LOGGER_NAMES = ("metaround.ai", "uvicorn.error", "uvicorn.access")


def setup_file_logging(
    log_dir: str = "logs",
    log_file: str = "server.log",
    level: int = logging.INFO,
) -> str:
    """서버 로그(앱 + uvicorn traceback)를 회전 파일에 기록한다. 파일 경로를 반환한다.

    stdout StreamHandler 는 그대로 두고 파일 핸들러를 추가로 부착하므로
    콘솔 출력은 유지된다. 10MB × 5 백업으로 회전한다.
    """
    global _file_handler_attached
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, log_file)
    if _file_handler_attached:
        return path

    handler = RotatingFileHandler(
        path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    )
    handler.setLevel(level)

    for name in _FILE_LOGGER_NAMES:
        lg = logging.getLogger(name)
        lg.addHandler(handler)
        if lg.level == logging.NOTSET or lg.level > level:
            lg.setLevel(level)

    _file_handler_attached = True
    _logger.info(
        json.dumps({"event": "file_logging_enabled", "path": path}, ensure_ascii=False)
    )
    return path


def _gpu_memory_mb() -> float | None:
    """현재 프로세스가 점유 중인 GPU 메모리(MB)를 반환한다. torch 미설치 시 None."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
    except ImportError:
        pass
    return None


def log_inference(
    strategy: str,
    latency_ms: float,
    image_count: int = 1,
    extra: dict | None = None,
) -> None:
    """AI 추론 결과를 JSON 한 줄로 기록한다."""
    record: dict[str, Any] = {
        "event": "ai_inference",
        "strategy": strategy,
        "latency_ms": round(latency_ms, 2),
        "image_count": image_count,
        "gpu_memory_mb": _gpu_memory_mb(),
    }
    if extra:
        record.update(extra)
    _logger.info(json.dumps(record, ensure_ascii=False))


@asynccontextmanager
async def measure(strategy_name: str, image_count: int = 1):
    """async with measure('DepthAnything') as m: ... → 자동으로 latency 기록."""
    start = time.perf_counter()
    meta: dict[str, Any] = {}
    try:
        yield meta
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        log_inference(strategy_name, elapsed_ms, image_count, extra=meta)
