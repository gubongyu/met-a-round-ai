import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import get_settings
from app.core.dependencies import (
    _depth_strategy,
    _layout_strategy,
    _registration_strategy,
)
from app.core.inference_gate import inference_gate
from app.infrastructure.persistence.database import AsyncSessionFactory

router = APIRouter(prefix="/health", tags=["Health"])
_logger = logging.getLogger("metaround.ai")

_DB_CHECK_TIMEOUT_S = 3.0
# 현재 analyze 파이프라인은 registration 전략만 쓴다 (facade 는 _registration_strategy 만 주입).
_UNUSED_NOTE = "현재 analyze 파이프라인 미사용 (registration 전략만 사용) — 준비 상태와 무관"


@router.get("")
async def health() -> dict:
    return {"status": "ok"}


async def _database_ok() -> bool:
    try:
        async with AsyncSessionFactory() as session:
            await asyncio.wait_for(session.execute(text("SELECT 1")), _DB_CHECK_TIMEOUT_S)
        return True
    except Exception as e:
        _logger.warning("readiness DB 확인 실패: %s: %s", type(e).__name__, e)
        return False


@router.get(
    "/ready",
    responses={
        200: {"description": "작업 접수 가능 — checks 전부 true"},
        503: {"description": "준비 안 됨 — false 인 check 확인"},
    },
)
async def health_ready(request: Request) -> JSONResponse:
    """
    작업 접수 준비 상태 (BE `ai_teammate_probe`·`real_integration` 계약).

    - `worker`: 잡 실행기 가동 — analyze/reconstruct 는 in-process BackgroundTasks 로
      돌므로 별도 워커 프로세스는 없고, lifespan 기동 완료~종료 시작 전이면 true.
    - `model`: registration 모델 로드 완료.
    - `database`: DB `SELECT 1` 응답 (3초 타임아웃).
    """
    checks = {
        "worker": bool(getattr(request.app.state, "accepting_jobs", False)),
        "model": _registration_strategy._model is not None,
        "database": await _database_ok(),
    }
    ready = all(checks.values())
    return JSONResponse(
        content={
            "status": "ready" if ready else "not_ready",
            "checks": checks,
            "registrationStrategy": get_settings().registration_strategy,
            "inference": inference_gate.stats(),
        },
        status_code=200 if ready else 503,
    )


@router.get("/gpu")
async def health_gpu() -> JSONResponse:
    """GPU 가용성과 현재 메모리 점유율을 반환한다."""
    info: dict = {"cudaAvailable": False, "deviceCount": 0, "devices": []}
    try:
        import torch

        info["cudaAvailable"] = torch.cuda.is_available()
        info["deviceCount"] = torch.cuda.device_count()
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["devices"].append(
                {
                    "index": i,
                    "name": props.name,
                    "totalMemoryMb": round(props.total_memory / 1024 / 1024, 1),
                    "allocatedMb": round(torch.cuda.memory_allocated(i) / 1024 / 1024, 1),
                    "reservedMb": round(torch.cuda.memory_reserved(i) / 1024 / 1024, 1),
                }
            )
    except ImportError:
        info["note"] = "torch not installed"

    status = 200 if info["cudaAvailable"] else 503
    return JSONResponse(content=info, status_code=status)


@router.get("/checkpoints")
async def health_checkpoints() -> JSONResponse:
    """모델 가중치 파일 존재 여부와 로드 상태를 반환한다."""
    settings = get_settings()
    depth_path = Path(settings.depth_checkpoint)
    layout_path = Path(settings.layout_checkpoint)

    result = {
        # analyze 파이프라인이 실제로 로드하는 전략. 준비 상태(status)의 기준이다.
        "registration": {
            "strategy": settings.registration_strategy,
            "modelLoaded": _registration_strategy._model is not None,
        },
        # depth/layout 은 현재 파이프라인에서 미사용 — GPU 상주 OOM 회피를 위해
        # startup 에 로드하지 않는다(main.py lifespan 참조). 파일 존재는 참고 정보일 뿐이다.
        "depth": {
            "used": False,
            "path": str(depth_path),
            "fileExists": depth_path.exists(),
            "modelLoaded": _depth_strategy._model is not None,
            "preloaded": False,
            "note": _UNUSED_NOTE,
        },
        "layout": {
            "used": False,
            "strategy": settings.layout_strategy,
            "path": str(layout_path),
            "fileExists": layout_path.exists(),
            "modelLoaded": _layout_strategy._model is not None,
            "preloaded": False,
            "note": _UNUSED_NOTE,
        },
    }

    status = 200 if result["registration"]["modelLoaded"] else 503
    return JSONResponse(content=result, status_code=status)
