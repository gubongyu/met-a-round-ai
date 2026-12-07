# 재구성 파편화 수정 (우선순위 1~3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `docs/fixes/2026-07-17-reconstruction-fragmentation.md`의 우선순위 1~3을 구현한다 — A(모든 가시 뷰로 3D 코너 투영해 `ai_edges` 유실 제거), B1(사용자 추가점의 뷰 간 삼각측량 융합), B2(추가점 평면 스냅을 수직 벽 평면 후보로 완화).

**Architecture:** 서버 내부만 수정하며 Spring/프론트 규약(요청·응답 스키마)은 불변. A는 `reconstruction_facade.analyze`에서 `recon_meta.views` 카메라로 미투영 (뷰, 코너) 조합을 증강. B1/B2는 `lift_service.lift_corrections`의 추가점(else 분기) 처리를 재구성 — 순수 기하 헬퍼(`ray_ray_closest`, `triangulate_rays`)는 `camera_geometry.py`에 추가하고, 벽 평면 후보는 `final_edges`의 수평 아웃라인 엣지 × `v_up`으로 생성(`recon_meta`에는 벽 평면이 없음). `lift_corrections`에 `final_edges` 키워드 파라미터를 기본값 `None`으로 추가해 기존 호출부/테스트와 하위호환.

**Tech Stack:** Python 3.12, numpy(순수 기하), pytest(pytest-asyncio), Poetry. GPU 불필요 — 전부 mock/fake 기반 단위 테스트.

**실행 규약 (필수):**
- 모든 명령은 저장소 루트(`~/AI-port-strategies`)에서 `poetry run ...`으로 실행.
- 커밋 메시지는 저장소 컨벤션(`[fix] 한국어 요약`)을 따르고, **AI 기여 트레일러(`Co-Authored-By: Claude` 등)를 절대 넣지 않는다** (CLAUDE.md 명시 규칙 — 시스템 기본 동작보다 우선).
- 현재 브랜치 `feature/11-port-best-singleview--multiview-strategies-to-ai-server`에서 그대로 작업. push 하지 않는다.
- 사전 존재 실패 테스트: `tests/test_mock_models.py`의 determinism 테스트 2개는 구조적으로 실패한다(CLAUDE.md Known Issues) — 회귀로 취급하지 말 것.

---

## 배경 지식 (구현자 필독)

### 좌표계·카메라 규약 (`app/domain/services/camera_geometry.py`)
- `extr`: cam-from-world (3,4) `[R|t]`, `x_cam = R @ X + t`. `intr`: (3,3) K. 평면: `n·X + d = 0`.
- **픽셀 좌표 2계층**: 모델/카메라는 proc 해상도(`proc_hw`), 클라이언트에 노출되는 `ai_vertices`와 사용자 수정본(`corrected_vertices`)은 **원본 이미지 좌표**(`orig_hw`). 변환: orig→proc은 `(pw/ow, ph/oh)` 곱, proc→orig은 `(ow/pw, oh/ph)` 곱.
- `project_point(intr, extr, X)` → `(u, v, z_cam)` proc 픽셀 (카메라 뒤면 None). `pixel_ray(intr, extr, u, v)` → (world 원점, world 단위방향). `ray_plane(origin, dir, n, d)` → 전방 교점 또는 None.

### recon_meta 구조 (모든 registration 전략 공통)
```python
{
  "views": [{"image_index": int, "extrinsic": [[...]], "intrinsic": [[...]],
             "proc_hw": [ph, pw], "orig_hw": [oh, ow]}, ...],
  "floor_plane": {"n": [...], "d": float} | None,
  "ceil_plane": {"n": [...], "d": float} | None,   # hybrid_consensus 는 항상 None!
  "v_up": [x, y, z],
}
```
벽 평면은 **어느 전략도 meta에 넣지 않는다** — B2의 벽 후보는 `final_edges`에서 만든다.

### mock 장면 (`models/mock_registration.py`) — 테스트의 기준 지오메트리
- 방: 4m×3m×2.5m 박스, z-up. 바닥 코너 z=0 (id `...0001`~`0004`), 천장 z=2.5 (`...0005`~`0008`).
- 엣지 12개: 바닥 아웃라인 4 + 천장 아웃라인 4 + 수직 모서리 4.
- 카메라 i: 중심 `(2, -5-0.5i, 1.25)`, +y 응시. `intr` f=500, c=(320,240), proc (480,640).
- **mock은 이미 8코너 전부를 모든 뷰에 투영한다** — Task 1 테스트는 views를 인위적으로 희소화한 fake 전략이 필요.
- 480×640 이미지를 입력하면 orig == proc이라 픽셀 스케일 = 1 (테스트 계산 단순화).

### 검증된 수치 예시 (테스트 기대값 도출 근거)
mock 뷰0 카메라(중심 `(2,-5,1.25)`)에서:
- 벽 위 점 `W = (1.0, 0.0, 1.25)` (앞벽 y=0, 중간 높이) → proc 픽셀 `(220, 240)`. 이 픽셀의 ray는 world 방향 `(-0.2, 1, 0)`(수평)이라 **현행 코드에서는 `direction @ v_up == 0` → floor 선택 → `ray_plane` 평행 → None → 점이 통째로 버려진다.** B2 적용 후에는 앞벽 평면(y=0)과 t=5에서 교차해 정확히 `(1, 0, 1.25)` 복원.
- 이미지 하단 픽셀 `(320, 450)` → ray `(0, 1, -0.42)` 방향 → 앞벽 y=0 교점은 z=-0.85로 바닥 아래 → **높이 게이트가 거부** → 기존 floor 스냅 폴백 유지 (기존 테스트 회귀 없음).
- 이미지 상단 픽셀 `(320, 30)` → 앞벽 교점 z=3.35로 천장 위 → 거부 → ceil 스냅 유지.

### B1 오병합 함정 (반드시 이 설계대로)
mock 카메라들은 거의 공축(모두 +y 응시, y로만 이동)이다. 서로 **다른** 코너를 향한 두 뷰의 ray도 무한직선 거리로는 0이 될 수 있다(둘 다 z=1.25 평면 위 비평행 직선 → 반드시 교차). 이때 교점은 카메라 **뒤**(t<0)다. 따라서 클러스터 병합 조건은 무한직선 거리만이 아니라 **closest-approach 파라미터 t1, t2가 모두 양수**여야 한다. 삼각측량 후에도 모든 멤버 카메라 전방(`(X - origin) @ direction > 0`) 확인 실패 시 융합을 포기하고 단일뷰 폴백으로 보낸다.

---

## File Structure

| 파일 | 작업 | 책임 |
|---|---|---|
| `app/domain/services/camera_geometry.py` | Modify | 순수 기하 헬퍼 추가: `ray_ray_closest`, `triangulate_rays` |
| `tests/test_camera_geometry.py` | Modify | 위 헬퍼 단위 테스트 추가 |
| `app/application/facades/reconstruction_facade.py` | Modify | A — analyze 전뷰 투영 증강 |
| `tests/test_facade_flow.py` | Modify | A 테스트 (희소 views fake 전략) |
| `app/domain/services/lift_service.py` | Modify | B1 — 추가점 클러스터링·삼각측량 / B2 — 벽 평면 후보 + 폴백 체인 |
| `tests/test_lift_service.py` | Modify | B1/B2 테스트 |

---

### Task 1: A — analyze 전뷰 투영 증강

**Files:**
- Modify: `app/application/facades/reconstruction_facade.py` (analyze 내 `proj_id` 블록 뒤)
- Test: `tests/test_facade_flow.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_facade_flow.py` 상단 import에 추가:

```python
from models.mock_registration import MockRegistrationModel
```

파일 끝에 추가:

```python
class SparseViewStrategy:
    """mock 결과의 views 를 '코너당 최초 1뷰'로 희소화한 fake.

    실사 hybrid_consensus 처럼 코너가 검출 뷰 1개에만 투영된 상황을 재현한다 —
    facade 증강이 없으면 공동가시 엣지가 유실된다.
    """

    async def register(self, images, depths, layouts):
        out = MockRegistrationModel().register(images)
        seen: set[str] = set()
        sparse = []
        for pv in out["views"]:
            if pv["vertex_id"] in seen:
                continue
            seen.add(pv["vertex_id"])
            sparse.append(pv)
        out["views"] = sparse
        return out


class EmptyMetaStrategy:
    """meta 없는 빈 결과 — 증강 로직의 None 안전성 검증."""

    async def register(self, images, depths, layouts):
        return {"vertices": [], "edges": [], "views": [], "meta": None}


@pytest.mark.asyncio
async def test_analyze_projects_corners_to_all_visible_views(repo):
    facade = ReconstructionFacade(
        registration_strategy=SparseViewStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]

    # mock 카메라는 8코너 전부 양 뷰에서 가시 → 증강 후 코너당 2뷰 투영
    views_of: dict = {}
    for av in room.ai_vertices:
        views_of.setdefault(av.source_vertex_id, set()).add(av.image_index)
    assert len(views_of) == 8
    assert all(v == {0, 1} for v in views_of.values())
    assert len(room.ai_vertices) == 16

    # 공동가시 복원 → 12엣지 × 2뷰 전부 생존
    assert len(room.ai_edges) == 24

    # 모델이 검출한 원 투영점(뷰0)의 좌표는 보존된다
    det = {(0, av.source_vertex_id): (av.x, av.y)
           for av in room.ai_vertices if av.image_index == 0}
    out = MockRegistrationModel().register(
        [__import__("numpy").zeros((480, 640, 3), "uint8")] * 2)
    from uuid import UUID
    for pv in out["views"]:
        if pv["image_index"] == 0:
            got = det[(0, UUID(pv["vertex_id"]))]
            assert got == (pytest.approx(pv["x"]), pytest.approx(pv["y"]))


@pytest.mark.asyncio
async def test_analyze_empty_meta_is_safe(repo):
    facade = ReconstructionFacade(
        registration_strategy=EmptyMetaStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )
    resp = await facade.analyze(_request())
    assert resp.ai_vertices == [] and resp.ai_edges == []
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: `test_analyze_projects_corners_to_all_visible_views` FAIL (증강 전 ai_vertices == 8, ai_edges < 24). `test_analyze_empty_meta_is_safe`는 현행 코드로도 PASS일 수 있음(안전망 테스트).

- [ ] **Step 3: 구현**

`app/application/facades/reconstruction_facade.py`:

import 추가 (파일 상단):

```python
import numpy as np

from app.domain.services.camera_geometry import project_point
```

`analyze`에서 기존 `for pv in result.get("views", []):` 루프 **직후**, `ai_edges` 블록 **직전**에 삽입:

```python
        # 증강: 검출 뷰 1개에만 묶인 코너를 기하적으로 보이는 모든 뷰에 투영한다.
        # 공동가시 뷰가 늘어야 3D 엣지가 ai_edges 로 살아남고 lift 융합도 강해진다.
        meta = result.get("meta") or {}
        for mv in meta.get("views", []):
            ii = int(mv["image_index"])
            intr, extr = np.array(mv["intrinsic"]), np.array(mv["extrinsic"])
            ph, pw = mv["proc_hw"]
            oh, ow = mv["orig_hw"]
            for fv in final_v_dtos:
                if (ii, fv.id) in proj_id:
                    continue  # 모델이 낸 원 검출 투영 우선
                p = project_point(intr, extr, np.array([fv.x, fv.y, fv.z]))
                if p is None:
                    continue
                u, v = p[0], p[1]
                if not (0.0 <= u < pw and 0.0 <= v < ph):
                    continue
                pid = uuid4()
                ai_vertices.append(Vertex(
                    id=pid, x=u * (ow / pw), y=v * (oh / ph), z=0.0,
                    image_index=ii, source_vertex_id=fv.id,
                ))
                proj_id[(ii, fv.id)] = pid
```

기존 `ai_edges` 루프는 수정 불필요 (`proj_id`가 조밀해지면 자동으로 엣지가 늘어난다).

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_facade_flow.py tests/test_lift_service.py -v`
Expected: 전부 PASS (기존 mock 기반 테스트는 mock views가 이미 조밀해 증강이 no-op).

- [ ] **Step 5: 커밋**

```bash
git add app/application/facades/reconstruction_facade.py tests/test_facade_flow.py
git commit -m "[fix] analyze 전뷰 투영 증강 — 코너를 가시 뷰 전부에 투영해 ai_edges 유실 제거"
```

---

### Task 2: 순수 기하 헬퍼 — ray_ray_closest / triangulate_rays

**Files:**
- Modify: `app/domain/services/camera_geometry.py`
- Test: `tests/test_camera_geometry.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_camera_geometry.py` 끝에 추가 (기존 import에 `ray_ray_closest`, `triangulate_rays` 추가):

```python
def test_ray_ray_closest_intersecting():
    # (1, 1, 0) 에서 교차하는 두 ray
    o1, d1 = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    r = ray_ray_closest(o1, d1, o2, d2)
    assert r is not None
    t1, t2, dist = r
    assert t1 == pytest.approx(1.0) and t2 == pytest.approx(1.0)
    assert dist == pytest.approx(0.0, abs=1e-12)


def test_ray_ray_closest_skew_distance():
    # z 로 0.5 벌어진 skew 쌍 → dist 0.5
    o1, d1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([0.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.0])
    t1, t2, dist = ray_ray_closest(o1, d1, o2, d2)
    assert dist == pytest.approx(0.5)


def test_ray_ray_closest_behind_camera_has_negative_t():
    # 교점이 두 원점 뒤 → t1, t2 < 0 (B1 오병합 게이트의 근거)
    o1, d1 = np.array([2.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    o2, d2 = np.array([-2.0, 0.0, 0.0]), np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)
    t1, t2, _ = ray_ray_closest(o1, d1, o2, d2)
    assert t1 < 0 and t2 < 0


def test_ray_ray_closest_parallel_returns_none():
    d = np.array([1.0, 0.0, 0.0])
    assert ray_ray_closest(np.zeros(3), d, np.array([0.0, 1.0, 0.0]), d) is None


def test_triangulate_rays_recovers_intersection():
    X = np.array([1.0, 2.0, 3.0])
    origins = [np.array([0.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])]
    dirs = [(X - o) / np.linalg.norm(X - o) for o in origins]
    got = triangulate_rays(origins, dirs)
    np.testing.assert_allclose(got, X, atol=1e-9)


def test_triangulate_rays_least_squares_midpoint():
    # 평행하지 않은 skew 쌍 → 최근접 구간의 중점
    o1, d1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    got = triangulate_rays([o1, o2], [d1, d2])
    np.testing.assert_allclose(got, [0.0, 0.0, 0.5], atol=1e-9)


def test_triangulate_rays_degenerate_returns_none():
    d = np.array([1.0, 0.0, 0.0])
    assert triangulate_rays([np.zeros(3), np.array([0.0, 1.0, 0.0])], [d, d]) is None
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_camera_geometry.py -v`
Expected: FAIL — `ImportError: cannot import name 'ray_ray_closest'`

- [ ] **Step 3: 구현**

`app/domain/services/camera_geometry.py` 끝에 추가:

```python
def ray_ray_closest(
    o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray
) -> tuple[float, float, float] | None:
    """두 직선의 최근접점 파라미터와 거리 → (t1, t2, dist). 평행이면 None.

    t 는 각 직선의 `o + t·d` 파라미터 — ray 로 쓸 때 t<0 이면 최근접점이 원점 뒤다.
    """
    d1 = np.asarray(d1, dtype=float)
    d2 = np.asarray(d2, dtype=float)
    w0 = np.asarray(o1, dtype=float) - np.asarray(o2, dtype=float)
    a, b, c = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2)
    d, e = float(d1 @ w0), float(d2 @ w0)
    denom = a * c - b * b
    if denom < _EPS:
        return None
    t1 = (b * e - c * d) / denom
    t2 = (a * e - b * d) / denom
    p1 = np.asarray(o1, dtype=float) + t1 * d1
    p2 = np.asarray(o2, dtype=float) + t2 * d2
    return t1, t2, float(np.linalg.norm(p1 - p2))


def triangulate_rays(origins: list, directions: list) -> np.ndarray | None:
    """여러 ray 의 최소제곱 교점 — Σ (I - d dᵀ)(X - o) = 0 을 푼다. 퇴화(near-parallel)면 None."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, directions):
        d = np.asarray(d, dtype=float)
        d = d / np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ np.asarray(o, dtype=float)
    if np.linalg.cond(A) > 1e8:
        return None
    return np.linalg.solve(A, b)
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_camera_geometry.py -v`
Expected: 전부 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/domain/services/camera_geometry.py tests/test_camera_geometry.py
git commit -m "[fix] camera_geometry 에 ray 최근접·최소제곱 삼각측량 헬퍼 추가"
```

---

### Task 3: B1 — 추가점 뷰 간 삼각측량 융합

**Files:**
- Modify: `app/domain/services/lift_service.py`
- Test: `tests/test_lift_service.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_lift_service.py` 끝에 추가 (기존 `scene2` fixture 재사용):

```python
from app.domain.services.camera_geometry import project_point


def _pixel_of(meta, image_index, X):
    """world 점 → 해당 뷰 원본 픽셀 (480×640 mock 은 orig==proc → 스케일 1)."""
    mv = next(m for m in meta["views"] if m["image_index"] == image_index)
    p = project_point(np.array(mv["intrinsic"]), np.array(mv["extrinsic"]), np.array(X))
    assert p is not None
    return p[0], p[1]


def test_added_point_in_two_views_fuses_to_one_triangulated_vertex(scene2):
    meta, finals, projs = scene2
    W = np.array([1.0, 0.0, 1.25])  # 앞벽 중간 높이 — 평면 스냅으로는 표현 불가
    corrected = _corrected_view(projs, 0, {f.id for f in finals}) \
        + _corrected_view(projs, 1, {f.id for f in finals})
    for ii in (0, 1):
        u, v = _pixel_of(meta, ii, W)
        corrected.append(Vertex(id=uuid4(), x=u, y=v, z=0.0,
                                image_index=ii, source_vertex_id=None))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 1                      # 뷰 2개 → 3D 점 1개로 융합
    np.testing.assert_allclose([news[0].x, news[0].y, news[0].z], W, atol=1e-6)


def test_added_points_far_apart_stay_separate(scene2):
    meta, finals, projs = scene2
    corrected = _corrected_view(projs, 0, {f.id for f in finals}) \
        + _corrected_view(projs, 1, {f.id for f in finals})
    u0, v0 = _pixel_of(meta, 0, np.array([0.5, 0.0, 1.25]))
    u1, v1 = _pixel_of(meta, 1, np.array([3.5, 0.0, 1.25]))
    corrected.append(Vertex(id=uuid4(), x=u0, y=v0, z=0.0, image_index=0, source_vertex_id=None))
    corrected.append(Vertex(id=uuid4(), x=u1, y=v1, z=0.0, image_index=1, source_vertex_id=None))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 2                      # 서로 다른 코너 → 융합 금지


def test_fused_added_point_edges_share_one_3d_id(scene2):
    meta, finals, projs = scene2
    all_ids = {f.id for f in finals}
    W = np.array([1.0, 0.0, 1.25])
    corrected = _corrected_view(projs, 0, all_ids) + _corrected_view(projs, 1, all_ids)
    added = []
    for ii in (0, 1):
        u, v = _pixel_of(meta, ii, W)
        a = Vertex(id=uuid4(), x=u, y=v, z=0.0, image_index=ii, source_vertex_id=None)
        added.append(a)
        corrected.append(a)
    anchor0 = next(cv for cv in corrected if cv.image_index == 0 and cv.source_vertex_id)
    anchor1 = next(cv for cv in corrected if cv.image_index == 1
                   and cv.source_vertex_id == anchor0.source_vertex_id)
    edges = [
        Edge(id=uuid4(), start_vertex_id=added[0].id, end_vertex_id=anchor0.id),
        Edge(id=uuid4(), start_vertex_id=added[1].id, end_vertex_id=anchor1.id),
    ]
    verts, out_edges = lift_corrections(meta, finals, corrected, edges)
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 1
    # 두 뷰의 추가점 사본이 같은 3D id 로 매핑 → 같은 앵커로 잇는 두 엣지는 1개로 dedup
    assert len(out_edges) == 1
    assert {out_edges[0].start_vertex_id, out_edges[0].end_vertex_id} == \
        {news[0].id, anchor0.source_vertex_id}
```

주의: `_pixel_of`의 mock 이미지는 480×640이라 orig==proc(스케일 1). `scene2` fixture가 이미 그렇게 만든다.

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_lift_service.py -v`
Expected: 새 테스트 3개 FAIL — 현행 코드는 벽 중간 높이 픽셀의 ray가 수평(`direction @ v_up == 0` → floor 선택 → `ray_plane` 평행 실패)이라 추가점이 통째로 버려지거나(news == 0), 융합 없이 뷰당 1개씩 생긴다.

- [ ] **Step 3: 구현**

`app/domain/services/lift_service.py` 전면 재작성:

```python
"""사용자 2D 수정본 → 3D lift (Phase 2 — 추론 없음).

analyze 가 저장한 recon_meta(카메라·평면·v_up)와 3D 결과(final_vertices)로:
  이동 — source_vertex_id 있는 점: 원본 3D 점의 카메라 깊이를 보존한 역투영, 다중 뷰는 평균
  삭제 — 모든 뷰에서 투영이 사라진 3D 점은 제거
  추가 — source 없는 점:
    ① 서로 다른 뷰의 ray 가 전방(t>0)에서 근접 교차하면 하나의 3D 점으로 삼각측량 융합
    ② 단일 뷰(또는 융합 실패)는 final_edges 수평 아웃라인으로 만든 수직 벽 평면 후보와 교차
    ③ 벽 후보 불일치 시 픽셀 ray ∩ {천장|바닥} 평면 폴백 (ray·v_up 부호로 평면 선택)
엣지 — corrected_edges 를 2D→3D id 매핑으로 전면 재구성 (중복·미지 정점 제거)
픽셀: 수정본은 원본 이미지 좌표 → proc 좌표로 변환 후 기하 계산.
주의: corrected_vertices 는 사용자가 유지한 **전체** 2D 점 집합이어야 한다 — 부재 = 삭제로 해석 (delta 전송 불가).
"""
import logging
from uuid import UUID, uuid4

import numpy as np

from app.domain.models import Edge, Vertex
from app.domain.services.camera_geometry import (
    pixel_ray,
    project_point,
    ray_plane,
    ray_ray_closest,
    triangulate_rays,
    unproject_depth,
)

logger = logging.getLogger(__name__)

_FALLBACK_MERGE_DIST = 0.15   # 장면 크기를 모를 때의 융합 임계 (metric 근사)
_MERGE_FRAC = 0.05            # 융합 임계 = 장면 대각선 × frac
_WALL_EXTENT_FRAC = 0.1       # 벽 세그먼트 범위 게이트 여유 (엣지 길이 비율)
_HEIGHT_MARGIN_FRAC = 0.05    # 벽 교점 높이 게이트 여유 (장면 대각선 비율)


def _view_params(recon_meta: dict, image_index: int | None):
    """image_index → (intr, extr, (sx, sy)) — sx/sy 는 원본→proc 스케일."""
    if image_index is None:
        return None
    for mv in recon_meta.get("views", []):
        if mv["image_index"] == image_index:
            ph, pw = mv["proc_hw"]
            oh, ow = mv["orig_hw"]
            return np.array(mv["intrinsic"]), np.array(mv["extrinsic"]), (pw / ow, ph / oh)
    return None


def _cluster_added_rays(adds: list[tuple[Vertex, np.ndarray, np.ndarray, int]],
                        tol: float) -> list[list[int]]:
    """추가점 ray 를 view-disjoint 클러스터로 묶는다.

    병합 조건: 클러스터에 같은 뷰가 없고, 모든 멤버와의 최근접 거리가 tol 미만이며
    최근접점이 양쪽 ray 전방(t>0) — 공축 카메라에서 다른 코너 ray 끼리의
    카메라-뒤 교차(오병합)를 t 게이트로 차단한다.
    """
    clusters: list[list[int]] = []
    for i, (_, o, d, ii) in enumerate(adds):
        placed = False
        for cl in clusters:
            if any(adds[j][3] == ii for j in cl):
                continue
            ok = True
            for j in cl:
                r = ray_ray_closest(o, d, adds[j][1], adds[j][2])
                if r is None or r[0] <= 0 or r[1] <= 0 or r[2] >= tol:
                    ok = False
                    break
            if ok:
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters


def _lift_added_single(origin: np.ndarray, direction: np.ndarray,
                       v_up: np.ndarray, floor, ceil) -> np.ndarray | None:
    """단일 뷰 추가점 — ray·v_up 부호로 {천장|바닥} 평면 선택 (기존 동작)."""
    plane = ceil if float(direction @ v_up) > 0 else floor
    if plane is None:
        return None
    return ray_plane(origin, direction, np.array(plane["n"]), float(plane["d"]))


def lift_corrections(
    recon_meta: dict,
    final_vertices: list[Vertex],
    corrected_vertices: list[Vertex],
    corrected_edges: list[Edge],
    final_edges: list[Edge] | None = None,
) -> tuple[list[Vertex], list[Edge]]:
    orig3d = {v.id: np.array([v.x, v.y, v.z]) for v in final_vertices}
    lifted: dict[UUID, list[np.ndarray]] = {}   # 3D id → lift 좌표 후보 (뷰별)
    corr2d_to_3d: dict[UUID, UUID] = {}          # 수정본 2D id → 3D id
    new_vertices: list[Vertex] = []
    adds: list[tuple[Vertex, np.ndarray, np.ndarray, int]] = []  # (cv, origin, dir, view)

    v_up = np.array(recon_meta["v_up"])
    floor = recon_meta.get("floor_plane")
    ceil = recon_meta.get("ceil_plane")

    for cv in corrected_vertices:
        params = _view_params(recon_meta, cv.image_index)
        if params is None:
            logger.warning("lift: 뷰 카메라 없음 — vertex %s (image_index=%s) 무시", cv.id, cv.image_index)
            continue
        intr, extr, (sx, sy) = params
        u, v = cv.x * sx, cv.y * sy

        if cv.source_vertex_id is not None:
            X0 = orig3d.get(cv.source_vertex_id)
            if X0 is None:
                logger.warning("lift: 원본 3D 점 없음 — source %s 무시", cv.source_vertex_id)
                continue
            p = project_point(intr, extr, X0)
            if p is None:
                logger.warning("lift: 원본 3D 점이 카메라 뒤 — source %s 무시", cv.source_vertex_id)
                continue
            X = unproject_depth(intr, extr, u, v, p[2])
            lifted.setdefault(cv.source_vertex_id, []).append(X)
            corr2d_to_3d[cv.id] = cv.source_vertex_id
        else:
            origin, direction = pixel_ray(intr, extr, u, v)
            adds.append((cv, origin, direction, int(cv.image_index)))

    # ── 추가점: 뷰 간 삼각측량 융합 → 단일뷰 평면 폴백 ────────────────────
    scene = (np.array([[v.x, v.y, v.z] for v in final_vertices])
             if len(final_vertices) >= 2 else None)
    diag = float(np.linalg.norm(scene.max(0) - scene.min(0))) if scene is not None else 0.0
    tol = _MERGE_FRAC * diag if diag > 0 else _FALLBACK_MERGE_DIST

    for cl in _cluster_added_rays(adds, tol):
        X = None
        if len(cl) >= 2:
            X = triangulate_rays([adds[j][1] for j in cl], [adds[j][2] for j in cl])
            if X is not None and any(
                float((X - adds[j][1]) @ adds[j][2]) <= 0 for j in cl
            ):
                X = None  # 카메라 뒤 삼각측량 — 융합 포기
        if X is not None:
            nid = uuid4()
            new_vertices.append(Vertex(id=nid, x=float(X[0]), y=float(X[1]), z=float(X[2])))
            for j in cl:
                corr2d_to_3d[adds[j][0].id] = nid
            continue
        for j in cl:  # 단일 뷰(또는 융합 실패) 폴백
            cv, origin, direction, _ = adds[j]
            Xs = _lift_added_single(origin, direction, v_up, floor, ceil)
            if Xs is None:
                logger.warning("lift: 추가점 평면 교차 실패 — vertex %s 무시", cv.id)
                continue
            nid = uuid4()
            new_vertices.append(Vertex(id=nid, x=float(Xs[0]), y=float(Xs[1]), z=float(Xs[2])))
            corr2d_to_3d[cv.id] = nid

    # 유지된 3D 점 = lift 후보가 있는 점 (없으면 전 뷰 삭제 → 제거)
    out_vertices = [
        Vertex(id=vid, x=float(np.mean([c[0] for c in cands])),
               y=float(np.mean([c[1] for c in cands])),
               z=float(np.mean([c[2] for c in cands])))
        for vid, cands in lifted.items()
    ] + new_vertices

    out_edges: list[Edge] = []
    seen: set[frozenset] = set()
    for ce in corrected_edges:
        a = corr2d_to_3d.get(ce.start_vertex_id)
        b = corr2d_to_3d.get(ce.end_vertex_id)
        if a is None or b is None or a == b:
            continue
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        out_edges.append(Edge(id=uuid4(), start_vertex_id=a, end_vertex_id=b))
    return out_vertices, out_edges
```

주의: 이 시점에서 `final_edges` 파라미터는 받기만 하고 아직 쓰지 않는다(Task 4에서 사용). 미사용 인자 lint 경고가 나면 Task 4까지 완료 후 사라진다 — Task 3 커밋에서는 파라미터 추가를 **생략해도 된다**(Task 4에서 추가). 생략 시 위 코드에서 `final_edges` 줄을 빼고 진행.

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_lift_service.py tests/test_facade_flow.py -v`
Expected: 전부 PASS — 기존 이동/삭제/평균/floor·ceil 추가 테스트 포함.

- [ ] **Step 5: 커밋**

```bash
git add app/domain/services/lift_service.py tests/test_lift_service.py
git commit -m "[fix] lift 추가점 뷰 간 삼각측량 융합 — 전방 게이트 클러스터로 미융합 중복점 제거"
```

---

### Task 4: B2 — 추가점 벽 평면 후보 (평면 스냅 완화)

**Files:**
- Modify: `app/domain/services/lift_service.py`
- Modify: `app/application/facades/reconstruction_facade.py:96-101` (`lift_corrections` 호출)
- Test: `tests/test_lift_service.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_lift_service.py` 에 추가:

```python
def _mock_final_edges(finals):
    """mock register 의 edges(start/end id) → Edge 목록."""
    out = MockRegistrationModel().register([np.zeros((480, 640, 3), np.uint8)])
    return [Edge(id=uuid4(), start_vertex_id=UUID(e["start"]), end_vertex_id=UUID(e["end"]))
            for e in out["edges"]]


def test_single_view_added_wall_point_snaps_to_wall_plane(scene):
    meta, finals, proj0 = scene
    W = np.array([1.0, 0.0, 1.25])  # 앞벽(y=0) 중간 높이 — floor/ceil 스냅 불가 지점
    u, v = _pixel_of(meta, 0, W)
    corrected = _corrected_from(proj0, set(proj0)) + [
        Vertex(id=uuid4(), x=u, y=v, z=0.0, image_index=0, source_vertex_id=None)
    ]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=_mock_final_edges(finals))
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1
    np.testing.assert_allclose([news[0].x, news[0].y, news[0].z], W, atol=1e-6)


def test_single_view_added_floor_point_still_snaps_to_floor(scene):
    """하단 픽셀 ray 의 벽 교점은 바닥 아래(높이 게이트 거부) → 기존 floor 스냅 유지."""
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=_mock_final_edges(finals))
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(0.0)


def test_single_view_added_ceiling_point_still_snaps_to_ceiling(scene):
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=60.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=_mock_final_edges(finals))
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(2.5)


def test_without_final_edges_falls_back_to_plane_snap(scene):
    """final_edges 미제공(기존 호출부) — 벽 후보 없이 종전 floor/ceil 동작 유지."""
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    verts, _ = lift_corrections(meta, finals, _corrected_from(proj0, set(proj0)) + [added], [])
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(0.0)
```

(`_pixel_of`는 Task 3에서 추가한 헬퍼. `Edge`, `UUID`는 파일 상단에 이미 import 되어 있음.)

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_lift_service.py -v`
Expected: `test_single_view_added_wall_point_snaps_to_wall_plane` FAIL (수평 ray → floor 평면 평행 → 추가점 소실, news == 0). `final_edges` 파라미터가 아직 없으면 TypeError — 그것도 정상 실패.

- [ ] **Step 3: 구현**

`app/domain/services/lift_service.py`:

① 시그니처에 `final_edges: list[Edge] | None = None` 추가 (Task 3에서 생략했다면 여기서).

② 벽 후보 빌더 추가 (`_lift_added_single` 위):

```python
def _wall_candidates(final_vertices: list[Vertex], final_edges: list[Edge] | None,
                     v_up: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray, float]]:
    """수평(아웃라인) final edge → 수직 벽 평면 후보 [(n, d, p0, edge_dir, edge_len)].

    벽 평면은 recon_meta 에 없으므로 확정 3D 아웃라인에서 유도한다. 수직 모서리
    (엣지 방향이 v_up 과 가까움)는 평면을 정의하지 않아 제외.
    """
    if not final_edges:
        return []
    pos = {v.id: np.array([v.x, v.y, v.z]) for v in final_vertices}
    walls: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, float]] = []
    for e in final_edges:
        a, b = pos.get(e.start_vertex_id), pos.get(e.end_vertex_id)
        if a is None or b is None:
            continue
        ev = b - a
        length = float(np.linalg.norm(ev))
        if length < 1e-9:
            continue
        ed = ev / length
        if abs(float(ed @ v_up)) > 0.3:
            continue  # 수직 모서리 엣지 — 벽 평면 정의 불가
        n = np.cross(ed, v_up)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n = n / nn
        walls.append((n, -float(n @ a), a, ed, length))
    return walls
```

③ `_lift_added_single`을 벽 후보 우선 + floor/ceil 폴백으로 교체:

```python
def _lift_added_single(origin: np.ndarray, direction: np.ndarray, v_up: np.ndarray,
                       floor, ceil, walls, h_lo: float, h_hi: float) -> np.ndarray | None:
    """단일 뷰 추가점 lift.

    ① 벽 평면 후보 중 세그먼트 범위·높이 게이트를 통과하는 최근접(t 최소) 교점
    ② 없으면 ray·v_up 부호로 {천장|바닥} 평면 스냅 (종전 동작)
    """
    best: tuple[float, np.ndarray] | None = None
    for n, d, p0, ed, length in walls:
        X = ray_plane(origin, direction, n, d)
        if X is None:
            continue
        s = float((X - p0) @ ed)
        margin = _WALL_EXTENT_FRAC * length
        if not (-margin <= s <= length + margin):
            continue
        h = float(X @ v_up)
        if not (h_lo <= h <= h_hi):
            continue
        t = float(np.linalg.norm(X - origin))
        if best is None or t < best[0]:
            best = (t, X)
    if best is not None:
        return best[1]
    plane = ceil if float(direction @ v_up) > 0 else floor
    if plane is None:
        return None
    return ray_plane(origin, direction, np.array(plane["n"]), float(plane["d"]))
```

④ `lift_corrections` 본문 — 클러스터 루프 **앞**에 후보·게이트 준비, 폴백 호출부 교체:

```python
    walls = _wall_candidates(final_vertices, final_edges, v_up)
    if scene is not None:
        heights = scene @ v_up
        h_margin = _HEIGHT_MARGIN_FRAC * diag
        h_lo, h_hi = float(heights.min()) - h_margin, float(heights.max()) + h_margin
    else:
        h_lo, h_hi = -np.inf, np.inf
```

(기존 `scene`/`diag` 계산은 Task 3에서 이미 클러스터 루프 앞에 있다 — 그 직후에 이 블록을 둔다.)

폴백 호출부:

```python
            Xs = _lift_added_single(origin, direction, v_up, floor, ceil, walls, h_lo, h_hi)
```

⑤ `app/application/facades/reconstruction_facade.py` 호출부 수정:

```python
            room.final_vertices, room.final_edges = lift_corrections(
                room.recon_meta,
                room.final_vertices,
                room.corrected_vertices,
                room.corrected_edges,
                final_edges=room.final_edges,
            )
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_lift_service.py tests/test_facade_flow.py tests/test_camera_geometry.py -v`
Expected: 전부 PASS. 특히 기존 `test_added_point_lifts_to_plane_by_v_up_sign`(final_edges 미제공 경로)과 신규 floor/ceil 회귀 테스트(벽 후보 존재 시 높이 게이트로 거부) 모두 PASS.

- [ ] **Step 5: 커밋**

```bash
git add app/domain/services/lift_service.py app/application/facades/reconstruction_facade.py tests/test_lift_service.py
git commit -m "[fix] lift 추가점 벽 평면 후보 스냅 — floor/ceil 강제 완화, 평면 스냅은 폴백으로"
```

---

### Task 5: 전체 검증 + 마무리

**Files:** 없음 (검증만)

- [ ] **Step 1: 전체 테스트**

Run: `poetry run pytest`
Expected: `tests/test_mock_models.py` determinism 2개(사전 존재 실패)를 제외한 전부 PASS. GPU 의존 테스트가 skip 되는 것은 정상.

- [ ] **Step 2: lint / type check**

Run: `poetry run ruff check .` → Expected: 오류 0
Run: `poetry run mypy app` → Expected: 신규 코드로 인한 오류 0 (사전 존재 오류가 있으면 그대로 두고 보고만)

- [ ] **Step 3: 오류 시 수정 후 재실행, 수정분이 있으면 커밋**

```bash
git add -A app tests
git commit -m "[fix] 재구성 파편화 수정 lint/type 후속 정리"
```

(수정분이 없으면 커밋 생략.)

- [ ] **Step 4: 문서 상태 갱신**

`docs/fixes/2026-07-17-reconstruction-fragmentation.md` 5행의 상태를 갱신:

```
상태: 진단 완료 · 우선순위 1~3 서버 반영 완료(2026-07-19, 우선순위 4 미착수 — 프론트 협의 필요)
```

```bash
git add docs/fixes/2026-07-17-reconstruction-fragmentation.md
git commit -m "[docs] 재구성 파편화 문서 상태 갱신 — 우선순위 1~3 반영 완료"
```

---

## 스코프 밖 (하지 않는다)

- 우선순위 4(B3, 뷰 간 엣지) — 프론트(AI-WEB) 협의 필요, 규약 의미 변경.
- room4 실데이터 재현 검증(`ai_edges ≥ 14`) — GPU/실사진 필요, 별도 수동 검증.
- push / PR 생성 — 사용자 지시 대기 (SSH 인증 이슈 별건).
