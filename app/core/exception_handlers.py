import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    MetARoundBaseError,
    ModelInferenceError,
    ModelLoadError,
    RepositoryError,
    RoomNotFoundError,
)

_logger = logging.getLogger("metaround.ai")


async def metaround_exception_handler(request: Request, exc: MetARoundBaseError) -> JSONResponse:
    status_map = {
        RoomNotFoundError: 404,
        ModelLoadError: 503,
        ModelInferenceError: 502,
        RepositoryError: 500,
    }
    status_code = next(
        (code for exc_type, code in status_map.items() if isinstance(exc, exc_type)),
        500,
    )
    # 원인 체인(__cause__)까지 전체 트레이스백을 남긴다 — 핸들러가 삼키면 진단 불가.
    _logger.error(
        "%s %s -> %s %s: %s",
        request.method,
        request.url.path,
        status_code,
        type(exc).__name__,
        exc,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=status_code,
        content={"detail": str(exc), "error_type": type(exc).__name__},
    )
