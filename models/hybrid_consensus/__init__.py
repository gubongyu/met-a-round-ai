"""hybrid_consensus — 단일뷰 검출 × VGGT 기하 합의·병합 (하이브리드 A×B).

단일뷰 최종 운영점을 뷰마다 실행하고 VGGT 공통 3D 좌표계 위에서 뷰 간
합의(consensus)로 병합한다: view-disjoint 3D 클러스터 → 확신 있는 부정만 제거 →
후보 승격 transfer. 가려진 BC 는 ray∩바닥평면으로 lift.

공개 API (전부 순수 numpy):
  _ray, _ray_plane        — 월드 광선·광선∩평면 헬퍼
  lift_detections         — 뷰별 2D 검출 → 공통 3D
  consensus_cluster       — 타입별 view-disjoint 3D 반경 클러스터
  cluster_visibility      — 클러스터 3D 점이 보이는 뷰 집합
  assemble_hybrid         — 증거 인지 합의 + 후보 풀 교차검증
  HybridConsensusModel    — 뷰별 단일뷰 검출 × VGGT 3D 합의 → registration dict
"""

from .consensus import (
    BC,
    TC,
    _ray,
    _ray_plane,
    assemble_hybrid,
    cluster_visibility,
    consensus_cluster,
    lift_detections,
)
from .model import HybridConsensusModel

__all__ = [
    "TC",
    "BC",
    "_ray",
    "_ray_plane",
    "lift_detections",
    "consensus_cluster",
    "cluster_visibility",
    "assemble_hybrid",
    "HybridConsensusModel",
]
