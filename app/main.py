import os

# VGGT 정합(vggt)은 8GB 카드에서 peak 가 총량에 근접한다. 기본 CUDA 캐싱 할당자는
# reserved 세그먼트 단편화로 실사용보다 큰 예약을 남겨 OOM 을 유발하므로, expandable
# 세그먼트로 단편화를 줄여 4뷰가 8GB 안에 들도록 한다. torch 최초 CUDA 할당 전에
# 설정되어야 효력이 있어 모든 앱 import 보다 앞에 둔다.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.dependencies import _registration_strategy
from app.core.logger import setup_file_logging
from app.core.exception_handlers import metaround_exception_handler
from app.core.exceptions import MetARoundBaseError
from app.interfaces.api.v1.endpoints import router
from app.interfaces.api.v1.health import router as health_router

_OPENAPI_TAGS = [
    {
        "name": "Rooms",
        "description": (
            "Room 생성·분석·수정·재구성 엔드포인트. "
            "**Phase 1** (`/analyze`) → **수정** (`/correction`) → **Phase 2** (`/reconstruct`) 순서로 호출합니다."
        ),
    },
    {
        "name": "Health",
        "description": "서버·GPU·체크포인트 상태 확인 엔드포인트.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # analyze 경로는 registration 전략만 사용한다 (facade 는 _registration_strategy 만 주입).
    # depth/layout 은 현재 파이프라인에서 추론에 쓰이지 않으므로 GPU 상주 로드하지 않는다:
    # 8GB 카드에서 이들 ~1GB 상주가 VGGT peak(~6GB) 와 겹쳐 8GB 를 넘겨 OOM 을 유발했다.
    await _registration_strategy.load_model(settings.registration_checkpoint)
    # /api/health/ready 의 worker check — BackgroundTasks 실행 가능 구간 표시
    app.state.accepting_jobs = True
    yield
    app.state.accepting_jobs = False


def create_app() -> FastAPI:
    settings = get_settings()
    # 요청 에러 traceback(uvicorn.error 포함)을 파일에 남긴다 — stdout 은 그대로 유지.
    if settings.log_to_file:
        setup_file_logging(settings.log_dir, settings.log_file)
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "met-a-round AI 서버 — Harness Engineering 기반 3D 실내 재구성 API\n\n"
            "## 호출 순서\n"
            "1. `POST /api/v1/rooms/analyze` — Phase 1: 이미지 분석\n"
            "2. `PATCH /api/v1/rooms/{room_id}/correction` — 사용자 수정 저장\n"
            "3. `POST /api/v1/rooms/{room_id}/reconstruct` — Phase 2: 3D 재구성\n"
            "4. `GET /api/v1/rooms/{room_id}` — 결과 조회\n"
        ),
        debug=settings.debug,
        lifespan=lifespan,
        openapi_tags=_OPENAPI_TAGS,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_exception_handler(MetARoundBaseError, metaround_exception_handler)

    app.include_router(router, prefix="/api")
    app.include_router(health_router, prefix="/api")
    return app


app = create_app()
