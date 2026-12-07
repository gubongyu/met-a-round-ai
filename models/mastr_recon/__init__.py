"""MASt3R 공용 인프라 — vendor 격리 subprocess worker + 순수 매칭 함수.

- worker.py: 독립 프로세스 전용(match / ga). in-process import 금지 (models 충돌).
- client.py: subprocess 호출 헬퍼 (run_match_pairs / run_ga).
- matching.py: 순수 함수(proc_size/transfer_point/dedup_points/get_matches/
  run_verify/prune_dets) + 운영점 상수. GPU 불필요.
"""

# 주의: MastrHybridModel(model.py)은 여기서 import 하지 않는다 — 그 모듈이
# HybridConsensusModel 을 상속하고, HybridConsensusModel 은 match_prune 경로에서
# `models.mastr_recon` 을 import 하므로 패키지 최상단 import 시 순환이 생긴다.
# MastrHybridModel 은 `from models.mastr_recon.model import MastrHybridModel` 로 쓴다.
from .adapter import ga_to_z, w2c_from_cam2w
from .client import run_ga, run_match_pairs
from .matching import (
    AGREE_TOL,
    MIN_MATCHES,
    R_MULT,
    dedup_points,
    get_matches,
    proc_size,
    prune_dets,
    run_verify,
    transfer_point,
)

__all__ = [
    "AGREE_TOL",
    "MIN_MATCHES",
    "R_MULT",
    "dedup_points",
    "ga_to_z",
    "get_matches",
    "proc_size",
    "prune_dets",
    "run_ga",
    "run_match_pairs",
    "run_verify",
    "transfer_point",
    "w2c_from_cam2w",
]
