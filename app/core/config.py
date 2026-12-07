from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "met-a-round AI Server"
    debug: bool = False

    # DB
    db_url: str = "mysql+aiomysql://user:password@localhost:3306/metaround"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # BE webhook 콜백 기본 URL (요청 webhookUrl 부재 시 폴백; env WEBHOOK_URL).
    # 기본 빈 값 = 통지 생략 — 외부 URL 을 코드에 박지 않는다(.env 로만 지정).
    webhook_url: str = ""
    # BE 내부 API(/api/internal/ai/**: webhook·원본 사진) 인증 키 — X-AI-Service-Key 헤더 값.
    # BE app.ai.service-key 와 동일해야 한다(env AI_SERVICE_KEY, 32바이트 이상).
    # 설정 시 ① 인바운드 /api/v1/** 요청의 헤더를 검증하고 ② 신뢰 origin 으로 나가는
    # webhook·이미지 요청에만 헤더를 붙인다. 빈 값 = 인증 OFF(로컬/CI).
    ai_service_key: str = ""
    # 키를 보내도 되는 BE origin (env BACKEND_BASE_URL, 예: http://backend.internal:8081).
    # WEBHOOK_URL 의 origin 도 자동 신뢰한다 — 그 외 호스트로는 키를 절대 보내지 않는다.
    backend_base_url: str = ""

    # 모델 전략 선택 ("mock" | "hawp" | "tcmax" | "single_view_final")
    #   layout_strategy = layout(vertices/edges) 검출기 구현 선택
    #   single_view_final = tc_boost TC + room_structure BC 단일뷰 최종 (real F1 0.623)
    layout_strategy: str = "mock"

    # Phase 2 정합 전략 ("mock" | "vggt" | "hybrid_consensus" | "hybrid_mastr" | "da3_footprint")
    #   vggt = VGGT 멀티뷰 metric 3D 평면교점 (GPU + facebook/VGGT-1B HF 가중치)
    #   hybrid_consensus = 단일뷰 최종 검출 × VGGT 3D 합의 (HAWP+seg+VGGT, GPU)
    #   hybrid_mastr = hybrid_consensus 의 3D 백본을 MASt3R sparse-GA 로 교체
    #     (VGGT-1B 불필요·mast3r 가중치 필요; real 동률 0.623 + 코너 미터 좌표)
    #   da3_footprint = DA3 멀티뷰 top-down footprint (법선-투표 Hough → 닫힌 방)
    #     (GPU + depth-anything/DA3-BASE HF 가중치 + GeoCalib 중력; 상대 좌표)
    registration_strategy: str = "mock"

    # hybrid_consensus MASt3R match-prune opt-in (env HYBRID_MATCH_PRUNE, 기본 false).
    #   true 면 VGGT 합의 전에 MASt3R 매칭으로 뷰 간 대응 없는 검출(확신 FP)을 prune.
    #   요청당 MASt3R subprocess(~2.6GB) 비용이 있어 기본 OFF (실험: S3D F1 0.405→0.413).
    hybrid_match_prune: bool = False

    # da3_footprint TC 코너 보강 소스 (env DA3_CORNER_MIX).
    #   "off"(기본) = footprint 단독 — 큐브 코너만 출력. BC 는 어느 값이든 항상 footprint 단독(가림 비대칭).
    #   "kink"(depth-only) = footprint ∪ 천장꺾임∩DA3-depth 3-way 링, room1 GT F1 0.500, HAWP 불필요.
    #          room6 0.375 < off 0.500 — 세로 스트라이프 벽 오발화·엣지 없는 독립 정점 추가로 기본에서 제외.
    #   "hawp"(최고정확도) = footprint ∪ HAWP junc(wall-ceiling), GT F1 0.595, HAWP .pth 가중치 필요.
    da3_corner_mix: str = "off"

    # da3_footprint metric 앵커 (env DA3_METRIC, 기본 false).
    #   true 면 Depth Pro(HF apple/DepthPro-hf) 로 상대→미터 스칼라 앵커 → 좌표·평면에 배율
    #   + meta.metric_scale/metric_note. F1/shape 불변. 절대값은 EXIF 좋은 방만 신뢰·±20%
    #   (줄자 GT 대기) 라 opt-in. Depth Pro(~1.9GB) 는 register() 시 지연 로드 후 해제.
    da3_metric: bool = False

    # 모델 체크포인트 경로
    depth_checkpoint: str = "checkpoints/depth_anything_v2_vitl.pth"
    layout_checkpoint: str = "checkpoints/led2net.pt"
    registration_checkpoint: str = "checkpoints/registration.pt"
    # HawpCornerStrategy 전용 — Mask2Former 로컬 디렉터리
    #   (layout_checkpoint 는 HAWP .pth 가중치로 사용)
    seg_checkpoint: str = "checkpoints/mask2former"
    # FinalSingleViewStrategy 전용 — LINEA 수직선 검출기 가중치
    linea_checkpoint: str = "checkpoints/linea_hgnetv2_l.pth"

    # 로깅 — 앱 관측 로그 + uvicorn 요청 에러 traceback 을 파일로 남긴다.
    log_to_file: bool = True
    log_dir: str = "logs"
    log_file: str = "server.log"

    # CORS
    allowed_origins: list[str] = ["*"]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
