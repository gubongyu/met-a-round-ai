"""run_vggt DPT 청킹 헬퍼 단위 테스트 (GPU/VGGT 불필요).

VGGT point_head(DPT)는 기본적으로 frames_chunk_size=8 로 전뷰를 한 번에 처리한다.
뷰 5+ 면 고해상도 activation peak 가 8GB 를 넘겨 OOM(CLAUDE.md VGGT OOM). 프레임
독립이므로 청킹은 결과 불변·메모리만 절감한다. 여기서는 청킹 강제 메커니즘만 검증한다.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.vggt_recon.runner import _chunk_point_head


class _Head:
    """VGGT DPTHead.forward 시그니처 모사 — frames_chunk_size 를 기록."""

    def forward(self, aggregated_tokens_list, images, patch_start_idx, frames_chunk_size=8):
        self.seen_chunk = frames_chunk_size
        return "ok"


class _Model:
    pass


def test_chunk_point_head_forces_bounded_chunk_size():
    m = _Model()
    m.point_head = _Head()
    _chunk_point_head(m, frames_chunk_size=1)
    # VGGT.forward 처럼 3개 위치인자로만 호출(frames_chunk_size 미전달)
    assert m.point_head.forward([], None, 0) == "ok"
    assert m.point_head.seen_chunk == 1


def test_chunk_point_head_default_is_one():
    m = _Model()
    m.point_head = _Head()
    _chunk_point_head(m)
    m.point_head.forward([], None, 0)
    assert m.point_head.seen_chunk == 1
