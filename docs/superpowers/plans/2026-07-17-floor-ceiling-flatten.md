# 수평면 평탄화 보정 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Phase 2 3D 확정 시 바닥을 무조건 평탄화하고 천장을 높이차가 방 높이의 15% 이하일 때만 평탄화하는 후처리 단계를 추가한다.

**Architecture:** 순수 도메인 서비스 `flatten_levels(recon_meta, vertices)` 를 새로 만들고, `ReconstructionFacade.reconstruct_3d` 의 미수정·수정 both 경로 마지막에 호출한다. recon_meta 의 바닥/천장 평면 높이로 코너의 v_up 방향 성분만 스냅하며 수평 위치·id·메타·엣지는 보존한다. `manhattan_service` 와 동일한 v_up / 평면높이 관례를 따른다.

**Tech Stack:** Python 3.12, numpy, pytest. 프레임워크 비의존 도메인 로직.

---

## File Structure

- **Create** `app/domain/services/level_service.py` — `flatten_levels` + 내부 헬퍼 `_plane_height`.
- **Create** `tests/test_level_service.py` — 단위 테스트.
- **Modify** `app/application/facades/reconstruction_facade.py` — import 추가 + `reconstruct_3d` 두 경로 끝에 `flatten_levels` 호출.
- **Modify** `tests/test_facade_flow.py` — 미수정 경로 평탄화 통합 테스트 1개 추가.

참고 관례(그대로 미러링): `app/domain/services/manhattan_service.py` 의 `_plane_height`(라인 23-33), v_up 정규화, e1/e2 수평 프레임. 테스트는 `tests/test_manhattan_service.py` 의 META/Vertex 스타일.

---

## Task 1: `flatten_levels` 도메인 서비스

**Files:**
- Create: `app/domain/services/level_service.py`
- Test: `tests/test_level_service.py`

- [ ] **Step 1: 실패 테스트 작성**

`tests/test_level_service.py` 생성:

```python
from uuid import uuid4

import numpy as np
import pytest

from app.domain.models import Vertex
from app.domain.services.level_service import flatten_levels

# z-up 방, 바닥 z=0 / 천장 z=2.5
META = {
    "v_up": [0.0, 0.0, 1.0],
    "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0},
    "ceil_plane": {"n": [0.0, 0.0, 1.0], "d": -2.5},
}


def _verts(coords):
    return [Vertex(id=uuid4(), x=x, y=y, z=z) for (x, y, z) in coords]


def test_floor_corners_flattened_and_horizontal_preserved():
    # 바닥 근처(z≈0) 코너가 흩어져 있어도 정확히 z=0 으로 평탄, x/y 는 보존
    verts = _verts([(0, 0, 0.0), (4, 0, 0.08), (4, 3, -0.05), (0, 3, 0.03)])
    out = flatten_levels(META, verts)
    for v, src in zip(out, verts):
        assert v.z == pytest.approx(0.0, abs=1e-9)
        assert (v.x, v.y) == (src.x, src.y)


def test_ceiling_small_spread_flattened_to_ceiling():
    # 천장 spread 0.1 < 0.15*2.5=0.375 → z=2.5 로 평탄
    verts = _verts([
        (0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0),
        (0, 0, 2.45), (4, 0, 2.55), (4, 3, 2.5), (0, 3, 2.52),
    ])
    out = flatten_levels(META, verts)
    for v in out[4:]:
        assert v.z == pytest.approx(2.5, abs=1e-9)


def test_ceiling_large_spread_preserved():
    # 천장 spread 0.8 > 0.375 → 보존(볼트 천장), 바닥은 여전히 평탄
    ceil = [(0, 0, 2.1), (4, 0, 2.9), (4, 3, 2.5), (0, 3, 2.4)]
    verts = _verts([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)] + ceil)
    out = flatten_levels(META, verts)
    assert sorted(round(v.z, 3) for v in out[4:]) == sorted(round(z, 3) for _, _, z in ceil)
    for v in out[:4]:
        assert v.z == pytest.approx(0.0, abs=1e-9)


def test_no_meta_or_no_floor_plane_is_noop():
    verts = _verts([(1, 2, 3.0), (4, 5, 6.0)])
    assert [(v.x, v.y, v.z) for v in flatten_levels(None, verts)] == [(1, 2, 3.0), (4, 5, 6.0)]
    assert [(v.x, v.y, v.z) for v in flatten_levels({"v_up": [0, 0, 1]}, verts)] == [
        (1, 2, 3.0), (4, 5, 6.0),
    ]


def test_floor_plane_only_snaps_near_gate_only():
    # 천장 평면 없음 → 바닥 gate 안쪽만 스냅, 먼(천장) 코너는 미변경
    meta = {"v_up": [0.0, 0.0, 1.0], "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0}}
    verts = _verts([(0, 0, 0.05), (4, 0, -0.03), (4, 3, 2.4), (0, 3, 2.5)])
    out = flatten_levels(meta, verts)
    assert out[0].z == pytest.approx(0.0, abs=1e-9)
    assert out[1].z == pytest.approx(0.0, abs=1e-9)
    assert out[2].z == pytest.approx(2.4, abs=1e-9)
    assert out[3].z == pytest.approx(2.5, abs=1e-9)


def test_ids_and_meta_preserved():
    sid = uuid4()
    verts = [Vertex(id=uuid4(), x=1.0, y=1.0, z=0.1, image_index=2, source_vertex_id=sid)]
    out = flatten_levels(META, verts)
    assert out[0].id == verts[0].id
    assert out[0].image_index == 2
    assert out[0].source_vertex_id == sid
    assert out[0].z == pytest.approx(0.0, abs=1e-9)
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `poetry run pytest tests/test_level_service.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.domain.services.level_service'`

- [ ] **Step 3: `flatten_levels` 구현**

`app/domain/services/level_service.py` 생성:

```python
"""수평면 평탄화 보정 — Phase 2 3D 확정 후처리 (추론 없음).

바닥은 평평하다는 사전지식을 무조건 반영하고, 천장은 높이차가 급격하지 않을 때만
평탄화한다(볼트·경사·단차 천장 보존). recon_meta 의 바닥/천장 평면 높이로 코너의
v_up 방향 성분만 스냅하며 수평 위치·id·메타·엣지는 보존한다.

manhattan_service 와 동일한 v_up / 평면높이(_plane_height) 관례를 따른다.
"""
import logging
from typing import Any

import numpy as np

from app.domain.models import Vertex

logger = logging.getLogger(__name__)


def _plane_height(
    plane: dict[str, Any] | None, v_up: "np.ndarray[Any, Any]", centroid_h: "np.ndarray[Any, Any]"
) -> float | None:
    """평면(n·X+d=0)의 v_up 좌표 높이 — 수평이 아니면(법선이 v_up 과 45° 이상) None."""
    if not plane:
        return None
    n = np.asarray(plane["n"], dtype=float)
    nv = float(n @ v_up)
    if abs(nv) < 0.5:
        return None
    return -(float(n @ centroid_h) + float(plane["d"])) / nv


def flatten_levels(
    recon_meta: dict[str, Any] | None,
    vertices: list[Vertex],
    *,
    floor_gate_frac: float = 0.25,
    ceil_flat_frac: float = 0.15,
) -> list[Vertex]:
    """바닥(무조건)·천장(조건부) 수평면 평탄화 — id/순서/수평위치 보존, 높이만 스냅."""
    if not recon_meta or not recon_meta.get("floor_plane") or len(vertices) == 0:
        return vertices

    v_up = np.asarray(recon_meta.get("v_up", [0.0, 0.0, 1.0]), dtype=float)
    nv = np.linalg.norm(v_up)
    if nv < 1e-9:
        return vertices
    v_up = v_up / nv

    p = np.array([[v.x, v.y, v.z] for v in vertices], dtype=float)
    h = p @ v_up                       # 코너별 v_up 높이
    hor = p - np.outer(h, v_up)        # 수평 성분
    centroid_h = hor.mean(axis=0)

    h_floor = _plane_height(recon_meta.get("floor_plane"), v_up, centroid_h)
    if h_floor is None:
        return vertices                # 바닥 평면이 수평 아니면 평탄 정의 불가
    h_ceil = _plane_height(recon_meta.get("ceil_plane"), v_up, centroid_h)

    # 수평 extent (천장 평면 부재 시 바닥 분류 gate 용) — manhattan 과 동일 e1/e2 프레임
    ref = np.array([0.0, 0.0, 1.0]) if abs(v_up[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v_up, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v_up, e1)
    extent = float(np.hypot(np.ptp(hor @ e1), np.ptp(hor @ e2)))

    # 분류: 바닥 / (천장) / 미변경
    if h_ceil is not None:
        is_floor = np.abs(h - h_floor) <= np.abs(h - h_ceil)
    else:
        is_floor = np.abs(h - h_floor) < floor_gate_frac * max(extent, 1e-9)

    new_h = h.copy()
    new_h[is_floor] = h_floor          # 바닥: 무조건 평탄

    # 천장: 조건부 평탄 (천장 평면 있고, 높이 spread 가 방 높이의 ceil_flat_frac 이하일 때만)
    if h_ceil is not None:
        is_ceil = ~is_floor
        if np.any(is_ceil):
            ch = h[is_ceil]
            spread = float(ch.max() - ch.min())
            room_h = abs(h_ceil - h_floor)
            if room_h > 1e-9 and spread <= ceil_flat_frac * room_h:
                new_h[is_ceil] = h_ceil

    # v_up 방향 성분만 new_h 로 이동 (수평 보존)
    p_new = p + np.outer(new_h - h, v_up)
    return [
        Vertex(id=v.id, x=float(q[0]), y=float(q[1]), z=float(q[2]),
               image_index=v.image_index, source_vertex_id=v.source_vertex_id)
        for v, q in zip(vertices, p_new)
    ]
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `poetry run pytest tests/test_level_service.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: lint/type 확인**

Run: `poetry run ruff check app/domain/services/level_service.py && poetry run mypy app/domain/services/level_service.py`
Expected: 에러 없음

- [ ] **Step 6: 커밋**

```bash
git add app/domain/services/level_service.py tests/test_level_service.py
git commit -m "[feature] 수평면 평탄화 서비스 — 바닥 무조건·천장 조건부(방높이 15%)"
```

---

## Task 2: facade `reconstruct_3d` 에 배선

**Files:**
- Modify: `app/application/facades/reconstruction_facade.py`
- Test: `tests/test_facade_flow.py`

- [ ] **Step 1: 실패 테스트 작성**

`tests/test_facade_flow.py` 끝에 추가 (기존 import 에 이미 `Vertex` 있음):

```python
@pytest.mark.asyncio
async def test_reconstruct_uncorrected_flattens_levels(repo, facade):
    """미수정 경로에서도 흩어진 바닥/천장 코너가 recon_meta 평면 높이로 평탄화된다."""
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    # mock final: 바닥 z=0 / 천장 z=2.5 (coplanar) → 높이를 흩뜨린다
    for v in room.final_vertices:
        v.z += 0.07 if v.z < 1.25 else -0.06
    await repo.update(room)

    await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    zs = {round(v.z, 6) for v in room.final_vertices}
    assert zs <= {0.0, 2.5}  # 바닥 0 / 천장 2.5 로 평탄
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `poetry run pytest tests/test_facade_flow.py::test_reconstruct_uncorrected_flattens_levels -v`
Expected: FAIL — `assert zs <= {0.0, 2.5}` 실패 (흩뜨린 z 값 0.07/2.44 가 그대로 남음)

- [ ] **Step 3: facade import 추가**

`app/application/facades/reconstruction_facade.py` 의 import 블록에서 `manhattan_service` import 바로 아래에 추가:

기존:
```python
from app.domain.services.manhattan_service import manhattan_snap
```
변경 후:
```python
from app.domain.services.level_service import flatten_levels
from app.domain.services.manhattan_service import manhattan_snap
```

- [ ] **Step 4: `reconstruct_3d` 에 평탄화 호출 추가**

`reconstruct_3d` 의 `if room.is_corrected:` 블록 끝(주석 `# 미수정: analyze 의 3D 결과(final_*)를 그대로 확정`)과 `room.status = RoomStatus.COMPLETED` 사이에 삽입:

기존:
```python
        # 미수정: analyze 의 3D 결과(final_*)를 그대로 확정

        room.status = RoomStatus.COMPLETED
```
변경 후:
```python
        # 미수정: analyze 의 3D 결과(final_*)를 그대로 확정

        # 수평면 평탄화 — 바닥 무조건·천장 조건부. both 경로 공통.
        # recon_meta None(mock 미수정) 이면 flatten_levels 가 no-op.
        room.final_vertices = flatten_levels(room.recon_meta, room.final_vertices)

        room.status = RoomStatus.COMPLETED
```

- [ ] **Step 5: 신규 테스트 통과 확인**

Run: `poetry run pytest tests/test_facade_flow.py::test_reconstruct_uncorrected_flattens_levels -v`
Expected: PASS

- [ ] **Step 6: 기존 facade 테스트 회귀 없음 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: 전부 PASS — 특히 `test_reconstruct_uncorrected_keeps_ai_final`(mock coplanar box 는 flatten no-op)과 `test_reconstruct_corrected_applies_manhattan_snap`(z ∈ {0, 2.5} 유지) 통과.

- [ ] **Step 7: 전체 테스트 스위트 확인**

Run: `poetry run pytest tests/test_level_service.py tests/test_facade_flow.py tests/test_manhattan_service.py tests/test_lift_service.py -v`
Expected: 전부 PASS

- [ ] **Step 8: 커밋**

```bash
git add app/application/facades/reconstruction_facade.py tests/test_facade_flow.py
git commit -m "[feature] reconstruct_3d 수평면 평탄화 배선 — 미수정·수정 both"
```

---

## Self-Review 결과

- **Spec coverage:** 바닥 무조건 평탄(Task1 Step3 `new_h[is_floor]=h_floor`, 테스트 `test_floor_corners_flattened`), 천장 조건부 15%(`spread <= ceil_flat_frac*room_h`, 테스트 small/large spread), both 경로(Task2 if 블록 밖 호출 + 미수정 테스트), no-op(테스트 `test_no_meta_or_no_floor_plane`), 바닥만 gate(테스트 `test_floor_plane_only`), id/메타 보존(테스트 `test_ids_and_meta_preserved`) — 스펙 전 항목 태스크 매핑됨.
- **Placeholder scan:** 없음. 모든 스텝에 실제 코드/명령/기대출력 포함.
- **Type consistency:** `flatten_levels(recon_meta, vertices, *, floor_gate_frac=0.25, ceil_flat_frac=0.15)` 시그니처가 Task1 정의·Task2 호출(위치인자 2개, 기본값 사용)·테스트 호출 전부 일치. `_plane_height` 시그니처는 manhattan_service 와 동일.
