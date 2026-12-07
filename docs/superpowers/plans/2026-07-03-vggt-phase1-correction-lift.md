# VGGT 선행 추론 + 2D 수정 3D lift 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** analyze에서 VGGT(또는 mock) 1회 추론으로 3D 코너 + 뷰별 2D 투영을 만들고, reconstruct는 추론 없이 사용자 2D 수정본(이동·삭제·추가)을 역투영/평면교차로 3D lift 한다.

**Architecture:** registration 포트 반환 계약을 `{vertices, edges, views, meta}`로 확장. analyze가 3D→`final_*` 초기값, 투영→`ai_*`(image_index+source_vertex_id), 카메라/평면→`Room.recon_meta`를 채운다. reconstruct는 `recon_meta`로 수정본을 lift. 순수 기하는 `app/domain/services/camera_geometry.py`, lift 규칙은 `app/domain/services/lift_service.py`.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy(async), numpy(순수 기하), pytest. GPU 경로는 `models/vggt_recon`, CI 경로는 `models/mock_registration`.

**스펙:** `docs/superpowers/specs/2026-07-03-vggt-phase1-correction-lift-design.md`

**공통 규약 (모든 태스크에서 동일):**
- extrinsic: cam-from-world `(3,4)` `[R|t]`, `x_cam = R @ X + t`. intrinsic: `(3,3)` K.
- 평면: `n·X + d = 0`, `|n|=1` (`models/vggt_recon/planes.py` fit_plane_ransac 규약과 동일).
- `views`/`ai_vertices`/`corrected_vertices`의 픽셀 좌표는 **원본 이미지 픽셀**. 기하 계산 전 `u_proc = u_orig * (proc_w / orig_w)`로 변환.
- 모든 명령은 저장소 루트에서 `poetry run ...`.
- 사전 존재 이슈: `test_mock_models.py`의 Mock determinism 테스트 2개는 원래 실패한다(uuid4) — 이번 작업과 무관, 신경 쓰지 말 것.

---

### Task 1: 도메인 모델 + DTO 확장 (`source_vertex_id`, `recon_meta`)

**Files:**
- Modify: `app/domain/models/vertex.py`
- Modify: `app/domain/models/room.py`
- Modify: `app/domain/schemas/vertex_schemas.py`
- Test: `tests/test_schemas_ext.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_schemas_ext.py
from uuid import UUID

from app.domain.models import Room, Vertex
from app.domain.schemas.vertex_schemas import VertexDTO

SRC = UUID("10000000-0000-0000-0000-000000000001")


def test_vertex_dto_source_vertex_id_camel_roundtrip():
    dto = VertexDTO(id=SRC, x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)
    dumped = dto.model_dump(by_alias=True)
    assert dumped["sourceVertexId"] == SRC
    parsed = VertexDTO.model_validate(
        {"id": str(SRC), "x": 1.0, "y": 2.0, "z": 0.0, "imageIndex": 0, "sourceVertexId": str(SRC)}
    )
    assert parsed.source_vertex_id == SRC


def test_vertex_dto_source_vertex_id_defaults_none():
    dto = VertexDTO(id=SRC, x=0.0, y=0.0, z=0.0)
    assert dto.source_vertex_id is None


def test_domain_vertex_and_room_new_fields():
    v = Vertex(x=1.0, y=2.0, z=3.0, source_vertex_id=SRC)
    assert v.source_vertex_id == SRC
    assert Vertex().source_vertex_id is None
    r = Room(recon_meta={"v_up": [0, 0, 1]})
    assert r.recon_meta["v_up"] == [0, 0, 1]
    assert Room().recon_meta is None
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_schemas_ext.py -v`
Expected: FAIL — `unexpected keyword argument 'source_vertex_id'` / `'recon_meta'`

- [ ] **Step 3: 구현**

`app/domain/models/vertex.py`의 `Vertex`에 필드 추가:

```python
@dataclass
class Vertex:
    id: UUID = field(default_factory=uuid4)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    image_index: int | None = None  # Phase 1: 어느 이미지에서 추출됐는지 (Phase 2 결과는 None)
    source_vertex_id: UUID | None = None  # 2D 투영점 → 원본 3D vertex 연결 (3D 점 자신은 None)
```

`app/domain/models/room.py`의 `Room` 끝(final_edges 아래)에 추가:

```python
    # analyze 재구성 메타 — 카메라(extr/intr)·바닥/천장 평면·v_up (수정본 3D lift 용, 응답 미노출)
    recon_meta: dict | None = None
```

`app/domain/schemas/vertex_schemas.py`:

```python
class VertexDTO(CamelModel):
    id: UUID
    x: float
    y: float
    z: float
    image_index: int | None = None
    source_vertex_id: UUID | None = None
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_schemas_ext.py -v`
Expected: PASS (3개)

- [ ] **Step 5: 커밋**

```bash
git add app/domain/models/vertex.py app/domain/models/room.py app/domain/schemas/vertex_schemas.py tests/test_schemas_ext.py
git commit -m "[feature] Vertex.source_vertex_id / Room.recon_meta 도메인·DTO 확장"
```

---

### Task 2: ORM + Repository 영속화

**Files:**
- Modify: `app/infrastructure/persistence/orm_models.py`
- Modify: `app/infrastructure/persistence/room_repository.py`
- Test: `tests/test_repository_mapping.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성** (DB 세션 불필요 — 매핑 헬퍼만 검증)

```python
# tests/test_repository_mapping.py
from uuid import UUID, uuid4

from app.domain.models import Room, RoomStatus, Vertex
from app.infrastructure.persistence.orm_models import DataSource, RoomORM, VertexORM
from app.infrastructure.persistence.room_repository import SQLRoomRepository

SRC = UUID("10000000-0000-0000-0000-000000000001")


def _repo() -> SQLRoomRepository:
    return SQLRoomRepository(session=None)  # 매핑 헬퍼는 세션 미사용


def test_build_vertex_orms_carries_source_vertex_id():
    room = Room(
        ai_vertices=[Vertex(x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)],
        corrected_vertices=[Vertex(x=3.0, y=4.0, z=0.0, image_index=1, source_vertex_id=SRC)],
        final_vertices=[Vertex(id=SRC, x=0.0, y=0.0, z=2.5)],
    )
    orms = _repo()._build_vertex_orms(room.id, room)
    ai = [o for o in orms if o.source == DataSource.AI][0]
    corr = [o for o in orms if o.source == DataSource.CORRECTED][0]
    fin = [o for o in orms if o.source == DataSource.FINAL][0]
    assert ai.source_vertex_id == SRC
    assert corr.source_vertex_id == SRC and corr.image_index == 1
    assert fin.source_vertex_id is None


def test_to_domain_restores_source_vertex_id_and_recon_meta():
    meta = {"v_up": [0.0, 0.0, 1.0]}
    orm = RoomORM(
        id=uuid4(), name="r", user_id=uuid4(), status="pending_correction",
        image_paths=[], is_corrected=False, recon_meta=meta,
    )
    orm.vertices = [VertexORM(id=uuid4(), source=DataSource.AI, room_id=orm.id,
                              x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)]
    orm.edges = []
    room = _repo()._to_domain(orm)
    assert room.recon_meta == meta
    assert room.ai_vertices[0].source_vertex_id == SRC
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_repository_mapping.py -v`
Expected: FAIL — `'source_vertex_id' is an invalid keyword argument` / `'recon_meta'`

- [ ] **Step 3: 구현**

`orm_models.py` — `RoomORM`에 (is_corrected 아래):

```python
    # analyze 재구성 메타 (카메라·평면·v_up) — 수정본 3D lift 용
    recon_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
```

`VertexORM`에 (image_index 아래):

```python
    # 2D 투영점 → 원본 3D(FINAL) vertex 연결. 3D 점 자신은 NULL. FK 미설정(FINAL 재작성 시 무결성 부담 회피).
    source_vertex_id: Mapped[UUID | None] = mapped_column(nullable=True)
```

`room_repository.py` 수정 3곳:

1. `_to_orm_base`에 `recon_meta=room.recon_meta,` 추가.
2. `update()`의 필드 복사부에 `orm.recon_meta = room.recon_meta` 추가.
3. `_build_vertex_orms` — 세 리스트 모두 `source_vertex_id=v.source_vertex_id` 인자 추가 (FINAL 항목 포함 — final vertex의 값은 어차피 None). 예 (AI 부분):

```python
            [VertexORM(id=v.id, room_id=room_id, x=v.x, y=v.y, z=v.z,
                       source=DataSource.AI, image_index=v.image_index,
                       source_vertex_id=v.source_vertex_id)
             for v in room.ai_vertices]
```

4. `_to_domain`의 `_v`:

```python
        def _v(o: VertexORM) -> Vertex:
            return Vertex(id=o.id, x=o.x, y=o.y, z=o.z, image_index=o.image_index,
                          source_vertex_id=o.source_vertex_id)
```

및 `Room(...)` 생성에 `recon_meta=orm.recon_meta,` 추가.

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_repository_mapping.py tests/test_schemas_ext.py -v`
Expected: PASS

- [ ] **Step 5: DB 스키마 주의사항 확인**

이 프로젝트는 alembic 미사용. `grep -rn "create_all" app/`로 테이블 생성 시점을 확인하고, 기존 dev DB가 있으면 다음 ALTER를 README 커밋 메시지에 남긴다 (실행은 사용자 몫):

```sql
ALTER TABLE rooms ADD COLUMN recon_meta JSON NULL;
ALTER TABLE vertices ADD COLUMN source_vertex_id CHAR(32) NULL;
```

- [ ] **Step 6: 커밋**

```bash
git add app/infrastructure/persistence/orm_models.py app/infrastructure/persistence/room_repository.py tests/test_repository_mapping.py
git commit -m "[feature] source_vertex_id/recon_meta 영속화 (VertexORM·RoomORM·repository)"
```

---

### Task 3: 순수 카메라 기하 서비스 (`camera_geometry`)

**Files:**
- Create: `app/domain/services/camera_geometry.py`
- Test: `tests/test_camera_geometry.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_camera_geometry.py
import numpy as np
import pytest

from app.domain.services.camera_geometry import (
    pixel_ray,
    project_point,
    ray_plane,
    unproject_depth,
)

# 카메라: (2,-5,1.25)에서 world +y 방향 응시, z-up world
_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_C = np.array([2.0, -5.0, 1.25])
EXTR = np.hstack([_R, (-_R @ _C).reshape(3, 1)])
INTR = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])


def test_project_unproject_roundtrip():
    X = np.array([1.0, 2.0, 0.5])
    u, v, z = project_point(INTR, EXTR, X)
    assert z > 0
    X_back = unproject_depth(INTR, EXTR, u, v, z)
    np.testing.assert_allclose(X_back, X, atol=1e-9)


def test_project_behind_camera_returns_none():
    assert project_point(INTR, EXTR, np.array([2.0, -10.0, 1.25])) is None


def test_pixel_ray_passes_through_point():
    X = np.array([3.0, 1.0, 2.0])
    u, v, _ = project_point(INTR, EXTR, X)
    origin, direction = pixel_ray(INTR, EXTR, u, v)
    np.testing.assert_allclose(origin, _C, atol=1e-9)
    t = np.dot(X - origin, direction)
    np.testing.assert_allclose(origin + t * direction, X, atol=1e-9)


def test_ray_plane_intersection():
    # 바닥 z=0: n=[0,0,1], d=0
    X = ray_plane(np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, -1.0]),
                  np.array([0.0, 0.0, 1.0]), 0.0)
    np.testing.assert_allclose(X, [0.0, 0.0, 0.0], atol=1e-12)


def test_ray_plane_parallel_or_backward_returns_none():
    n, d = np.array([0.0, 0.0, 1.0]), 0.0
    assert ray_plane(np.array([0, 0, 2.0]), np.array([1.0, 0, 0]), n, d) is None  # 평행
    assert ray_plane(np.array([0, 0, 2.0]), np.array([0, 0, 1.0]), n, d) is None  # 후방
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_camera_geometry.py -v`
Expected: FAIL — `ModuleNotFoundError: app.domain.services.camera_geometry`

- [ ] **Step 3: 구현**

```python
# app/domain/services/camera_geometry.py
"""핀홀 카메라 기하 — 투영/깊이보존 역투영/ray-평면 교차 (순수 numpy).

규약:
  extr : cam-from-world (3,4) [R|t], x_cam = R @ X + t
  intr : (3,3) K
  평면 : n·X + d = 0, |n| = 1
픽셀 좌표는 이 모듈에서는 항상 카메라 처리 해상도 기준 — 원본↔proc 스케일 변환은 호출자 책임.
"""
import numpy as np

_EPS = 1e-9


def project_point(intr: np.ndarray, extr: np.ndarray, X) -> tuple[float, float, float] | None:
    """world 3D → (u, v, z_cam). 카메라 뒤(z<=0)면 None."""
    x_cam = extr[:, :3] @ np.asarray(X, dtype=float) + extr[:, 3]
    z = float(x_cam[2])
    if z <= _EPS:
        return None
    uv = intr @ (x_cam / z)
    return float(uv[0]), float(uv[1]), z


def unproject_depth(intr: np.ndarray, extr: np.ndarray, u: float, v: float, z_cam: float) -> np.ndarray:
    """픽셀 (u,v) + 카메라 깊이 z_cam → world 3D (깊이 보존 역투영)."""
    x_cam = z_cam * (np.linalg.inv(intr) @ np.array([u, v, 1.0]))
    R, t = extr[:, :3], extr[:, 3]
    return R.T @ (x_cam - t)


def pixel_ray(intr: np.ndarray, extr: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """픽셀 → (world 카메라 중심, world 단위 방향 벡터)."""
    R, t = extr[:, :3], extr[:, 3]
    d_world = R.T @ (np.linalg.inv(intr) @ np.array([u, v, 1.0]))
    return -R.T @ t, d_world / np.linalg.norm(d_world)


def ray_plane(origin: np.ndarray, direction: np.ndarray, n: np.ndarray, d: float) -> np.ndarray | None:
    """ray ∩ 평면(n·X + d = 0). 전방(t>0) 교점 없으면 None."""
    denom = float(np.dot(n, direction))
    if abs(denom) < _EPS:
        return None
    t = -(float(np.dot(n, origin)) + d) / denom
    if t <= _EPS:
        return None
    return np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_camera_geometry.py -v`
Expected: PASS (5개)

- [ ] **Step 5: 커밋**

```bash
git add app/domain/services/camera_geometry.py tests/test_camera_geometry.py
git commit -m "[feature] camera_geometry 순수 기하 서비스 (투영/역투영/ray-평면)"
```

---

### Task 4: MockRegistrationModel 신계약 (결정적 박스 + 핀홀 투영 + meta)

**Files:**
- Modify: `models/mock_registration.py` (전면 재작성)
- Modify: `app/infrastructure/ai/registration_impl.py` (register 호출부)
- Modify: `app/infrastructure/ai/strategies/mock_registration_strategy.py` (위임으로 교체)
- Modify: `tests/test_mock_models.py` (registration 관련 기존 테스트 신계약으로 갱신)
- Test: `tests/test_mock_registration_contract.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_mock_registration_contract.py
import numpy as np

from models.mock_registration import MockRegistrationModel


def _images(n=2, h=960, w=1280):
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_register_returns_new_contract_keys():
    out = MockRegistrationModel().register(_images())
    assert set(out) == {"vertices", "edges", "views", "meta"}
    assert len(out["vertices"]) == 8          # 4m×3m×2.5m 박스 8코너
    assert len(out["edges"]) == 12            # 바닥4 + 천장4 + 수직4
    assert out["meta"]["v_up"] == [0.0, 0.0, 1.0]
    assert out["meta"]["floor_plane"] == {"n": [0.0, 0.0, 1.0], "d": 0.0}
    assert out["meta"]["ceil_plane"] == {"n": [0.0, 0.0, 1.0], "d": -2.5}
    assert len(out["meta"]["views"]) == 2


def test_views_reference_vertices_and_are_deterministic():
    m = MockRegistrationModel()
    out1, out2 = m.register(_images()), m.register(_images())
    assert out1 == out2                       # 결정적
    vids = {v["id"] for v in out1["vertices"]}
    for pv in out1["views"]:
        assert pv["vertex_id"] in vids
        assert pv["image_index"] in (0, 1)


def test_views_scaled_to_original_pixels():
    out = MockRegistrationModel().register(_images(n=1, h=960, w=1280))
    # proc 해상도 (480,640) → 원본 (960,1280): 픽셀은 원본 좌표계
    for pv in out["views"]:
        assert 0 <= pv["x"] < 1280 and 0 <= pv["y"] < 960
    mv = out["meta"]["views"][0]
    assert mv["proc_hw"] == [480, 640] and mv["orig_hw"] == [960, 1280]
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_mock_registration_contract.py -v`
Expected: FAIL — `register() missing ... arguments` (구 시그니처)

- [ ] **Step 3: `models/mock_registration.py` 전면 재작성**

```python
"""
MockRegistrationModel
  GPU 없이 결정적 3D 박스(4m×3m×2.5m, z-up) + 뷰별 핀홀 투영 + 카메라/평면 메타를 반환한다.
  registration 포트 신계약 {"vertices","edges","views","meta"} 의 CI-안전 구현.
  카메라는 방 밖 (2, -5-0.5i, 1.25) 에서 +y 방향을 응시 — 8코너 전부 전방·프레임 내.
"""

import numpy as np

# 바닥 4 + 천장 4 (id 는 고정 — 결정성)
_BOX: list[tuple[str, float, float, float]] = [
    ("10000000-0000-0000-0000-000000000001", 0.0, 0.0, 0.0),
    ("10000000-0000-0000-0000-000000000002", 4.0, 0.0, 0.0),
    ("10000000-0000-0000-0000-000000000003", 4.0, 3.0, 0.0),
    ("10000000-0000-0000-0000-000000000004", 0.0, 3.0, 0.0),
    ("10000000-0000-0000-0000-000000000005", 0.0, 0.0, 2.5),
    ("10000000-0000-0000-0000-000000000006", 4.0, 0.0, 2.5),
    ("10000000-0000-0000-0000-000000000007", 4.0, 3.0, 2.5),
    ("10000000-0000-0000-0000-000000000008", 0.0, 3.0, 2.5),
]
# 바닥 아웃라인 4 + 천장 아웃라인 4 + 수직 모서리 4
_EDGE_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0),
               (4, 5), (5, 6), (6, 7), (7, 4),
               (0, 4), (1, 5), (2, 6), (3, 7)]

_INTR = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
_PROC_HW = (480, 640)
# cam z축=world +y, cam x축=world +x, cam y축=world -z (이미지 y가 아래로)
_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class MockRegistrationModel:
    def load(self, checkpoint_path: str) -> None:
        pass

    def register(self, images: list[np.ndarray]) -> dict:
        """RGB 이미지 N개 → {"vertices","edges","views","meta"} (결정적)."""
        vertices = [{"id": vid, "x": x, "y": y, "z": z} for vid, x, y, z in _BOX]
        edges = [{"start": _BOX[a][0], "end": _BOX[b][0]} for a, b in _EDGE_PAIRS]

        views: list[dict] = []
        meta_views: list[dict] = []
        ph, pw = _PROC_HW
        for i, img in enumerate(images):
            cam_center = np.array([2.0, -5.0 - 0.5 * i, 1.25])
            extr = np.hstack([_R, (-_R @ cam_center).reshape(3, 1)])
            oh, ow = int(img.shape[0]), int(img.shape[1])
            sx, sy = ow / pw, oh / ph
            for vid, x, y, z in _BOX:
                x_cam = _R @ np.array([x, y, z]) + extr[:, 3]
                if x_cam[2] <= 1e-9:
                    continue
                uv = _INTR @ (x_cam / x_cam[2])
                u, v = float(uv[0]), float(uv[1])
                if not (0.0 <= u < pw and 0.0 <= v < ph):
                    continue
                views.append({"image_index": i, "vertex_id": vid, "x": u * sx, "y": v * sy})
            meta_views.append({
                "image_index": i,
                "extrinsic": extr.tolist(),
                "intrinsic": _INTR.tolist(),
                "proc_hw": [ph, pw],
                "orig_hw": [oh, ow],
            })

        meta = {
            "views": meta_views,
            "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0},
            "ceil_plane": {"n": [0.0, 0.0, 1.0], "d": -2.5},
            "v_up": [0.0, 0.0, 1.0],
        }
        return {"vertices": vertices, "edges": edges, "views": views, "meta": meta}
```

- [ ] **Step 4: 래퍼 2곳 갱신**

`app/infrastructure/ai/registration_impl.py`의 `register` 본문 호출부만 교체:

```python
            async with measure("Registration", image_count=len(images)):
                return await asyncio.to_thread(self._model.register, images)
```

`app/infrastructure/ai/strategies/mock_registration_strategy.py` 전면 교체 (고정 dict 삭제, 모델 위임 — 계약 단일 출처):

```python
"""
MockRegistrationStrategy
  GPU 없이 MockRegistrationModel 의 결정적 박스+투영 결과를 즉시 반환한다.
"""

import numpy as np

from app.domain.strategies.registration_base import AbstractRegistrationStrategy
from models.mock_registration import MockRegistrationModel


class MockRegistrationStrategy(AbstractRegistrationStrategy):
    def __init__(self) -> None:
        self._model = MockRegistrationModel()

    async def load_model(self, checkpoint_path: str) -> None:
        pass

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        return self._model.register(images)
```

- [ ] **Step 5: 기존 테스트 갱신**

`grep -n "registration\|Registration" tests/test_mock_models.py`로 구 시그니처(`register(depth_maps, layouts)`) 호출 테스트를 찾아 신 시그니처(`register(images)`)와 신 계약 키 검증으로 고친다. determinism 사전 실패 2개(레이아웃 쪽)는 건드리지 않는다.

- [ ] **Step 6: 통과 확인**

Run: `poetry run pytest tests/test_mock_registration_contract.py tests/test_mock_models.py -v`
Expected: 신규 3개 + 갱신분 PASS (사전 존재 determinism 실패 2개 제외)

- [ ] **Step 7: 커밋**

```bash
git add models/mock_registration.py app/infrastructure/ai/registration_impl.py app/infrastructure/ai/strategies/mock_registration_strategy.py tests/test_mock_registration_contract.py tests/test_mock_models.py
git commit -m "[feature] mock registration 신계약 — 결정적 박스+핀홀 투영+카메라/평면 meta"
```

---

### Task 5: lift_service — 수정본(이동·삭제·추가) → 3D

**Files:**
- Create: `app/domain/services/lift_service.py`
- Test: `tests/test_lift_service.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성** (mock meta를 픽스처로 재사용 — 기하 일관성 보장)

```python
# tests/test_lift_service.py
from uuid import UUID, uuid4

import numpy as np
import pytest

from app.domain.models import Edge, Vertex
from app.domain.services.lift_service import lift_corrections
from models.mock_registration import MockRegistrationModel


@pytest.fixture()
def scene():
    """mock 결과에서 (recon_meta, final_vertices, 뷰0 투영 dict) 준비."""
    out = MockRegistrationModel().register([np.zeros((480, 640, 3), np.uint8)])
    finals = [Vertex(id=UUID(v["id"]), x=v["x"], y=v["y"], z=v["z"]) for v in out["vertices"]]
    proj0 = {UUID(pv["vertex_id"]): pv for pv in out["views"] if pv["image_index"] == 0}
    return out["meta"], finals, proj0


def _corrected_from(proj0, keep_ids):
    """투영 dict → 수정본 Vertex 목록 (미이동 그대로)."""
    return [
        Vertex(id=uuid4(), x=pv["x"], y=pv["y"], z=0.0, image_index=0, source_vertex_id=vid)
        for vid, pv in proj0.items() if vid in keep_ids
    ]


def test_unmoved_points_roundtrip_to_original_3d(scene):
    meta, finals, proj0 = scene
    corrected = _corrected_from(proj0, set(proj0))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    assert len(verts) == len(finals)
    by_id = {v.id: v for v in verts}
    for f in finals:
        got = by_id[f.id]
        np.testing.assert_allclose([got.x, got.y, got.z], [f.x, f.y, f.z], atol=1e-6)


def test_moved_point_changes_3d_but_preserves_depth_plane(scene):
    meta, finals, proj0 = scene
    target = finals[0]
    corrected = _corrected_from(proj0, set(proj0))
    for cv in corrected:
        if cv.source_vertex_id == target.id:
            cv.x += 50.0  # 원본픽셀 +50px 이동
    verts, _ = lift_corrections(meta, finals, corrected, [])
    got = {v.id: v for v in verts}[target.id]
    assert abs(got.x - target.x) > 0.01          # 3D가 실제로 이동
    # 깊이 보존: 카메라 y=-5 기준 depth = X.y - (-5) 유지 (mock 카메라는 +y 응시)
    assert got.y == pytest.approx(target.y, abs=1e-6)


def test_deleted_everywhere_removes_3d_vertex(scene):
    meta, finals, proj0 = scene
    dropped = finals[0].id
    corrected = _corrected_from(proj0, set(proj0) - {dropped})
    verts, _ = lift_corrections(meta, finals, corrected, [])
    assert dropped not in {v.id for v in verts}
    assert len(verts) == len(finals) - 1


def test_added_point_lifts_to_plane_by_v_up_sign(scene):
    meta, finals, proj0 = scene
    # 이미지 하단(v 큼) 픽셀 → 아래 방향 ray → 바닥 z=0 / 상단 → 천장 z=2.5
    added_floor = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    added_ceil = Vertex(id=uuid4(), x=640.0, y=60.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added_floor, added_ceil]
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    zs = sorted(round(v.z, 6) for v in news)
    assert zs == [0.0, 2.5]


def test_edges_remapped_to_3d_ids_and_deduped(scene):
    meta, finals, proj0 = scene
    corrected = _corrected_from(proj0, set(proj0))
    c0, c1 = corrected[0], corrected[1]
    edges = [
        Edge(id=uuid4(), start_vertex_id=c0.id, end_vertex_id=c1.id),
        Edge(id=uuid4(), start_vertex_id=c1.id, end_vertex_id=c0.id),  # 중복(역방향)
        Edge(id=uuid4(), start_vertex_id=c0.id, end_vertex_id=uuid4()),  # 미지 정점 → drop
    ]
    _, out_edges = lift_corrections(meta, finals, corrected, edges)
    assert len(out_edges) == 1
    assert {out_edges[0].start_vertex_id, out_edges[0].end_vertex_id} == \
        {c0.source_vertex_id, c1.source_vertex_id}


def test_stale_source_id_skipped_with_no_crash(scene):
    meta, finals, proj0 = scene
    ghost = Vertex(id=uuid4(), x=100.0, y=100.0, z=0.0, image_index=0, source_vertex_id=uuid4())
    verts, _ = lift_corrections(meta, finals, _corrected_from(proj0, set(proj0)) + [ghost], [])
    assert len(verts) == len(finals)
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_lift_service.py -v`
Expected: FAIL — `ModuleNotFoundError: app.domain.services.lift_service`

- [ ] **Step 3: 구현**

```python
# app/domain/services/lift_service.py
"""사용자 2D 수정본 → 3D lift (Phase 2 — 추론 없음).

analyze 가 저장한 recon_meta(카메라·평면·v_up)와 3D 결과(final_vertices)로:
  이동 — source_vertex_id 있는 점: 원본 3D 점의 카메라 깊이를 보존한 역투영, 다중 뷰는 평균
  삭제 — 모든 뷰에서 투영이 사라진 3D 점은 제거
  추가 — source 없는 점: 픽셀 ray ∩ {천장|바닥} 평면 (ray·v_up 부호로 평면 선택)
엣지 — corrected_edges 를 2D→3D id 매핑으로 전면 재구성 (중복·미지 정점 제거)
픽셀: 수정본은 원본 이미지 좌표 → proc 좌표로 변환 후 기하 계산.
"""
import logging
from uuid import UUID, uuid4

import numpy as np

from app.domain.models import Edge, Vertex
from app.domain.services.camera_geometry import (
    pixel_ray,
    project_point,
    ray_plane,
    unproject_depth,
)

logger = logging.getLogger(__name__)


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


def lift_corrections(
    recon_meta: dict,
    final_vertices: list[Vertex],
    corrected_vertices: list[Vertex],
    corrected_edges: list[Edge],
) -> tuple[list[Vertex], list[Edge]]:
    orig3d = {v.id: np.array([v.x, v.y, v.z]) for v in final_vertices}
    lifted: dict[UUID, list[np.ndarray]] = {}   # 3D id → lift 좌표 후보 (뷰별)
    corr2d_to_3d: dict[UUID, UUID] = {}          # 수정본 2D id → 3D id
    new_vertices: list[Vertex] = []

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
            plane = ceil if float(direction @ v_up) > 0 else floor
            if plane is None:
                logger.warning("lift: 추가점 대상 평면 없음 — vertex %s 무시", cv.id)
                continue
            X = ray_plane(origin, direction, np.array(plane["n"]), float(plane["d"]))
            if X is None:
                logger.warning("lift: ray-평면 교차 실패 — vertex %s 무시", cv.id)
                continue
            nid = uuid4()
            new_vertices.append(Vertex(id=nid, x=float(X[0]), y=float(X[1]), z=float(X[2])))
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

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_lift_service.py -v`
Expected: PASS (6개)

- [ ] **Step 5: 커밋**

```bash
git add app/domain/services/lift_service.py tests/test_lift_service.py
git commit -m "[feature] lift_service — 2D 수정본(이동·삭제·추가) 3D lift"
```

---

### Task 6: 포트 계약 문서 + Facade `analyze` 재작성

**Files:**
- Modify: `app/domain/strategies/registration_base.py` (docstring)
- Modify: `app/application/facades/reconstruction_facade.py`
- Modify: `app/core/dependencies.py` (facade 조립부)
- Create: `tests/fakes.py` (공용 테스트 더블 — `tests/`는 패키지가 아니므로 pytest가 sys.path에 넣어주는 평면 모듈로 공유)
- Test: `tests/test_facade_flow.py` (신규)

- [ ] **Step 1: 공용 fake + 실패하는 테스트 작성**

```python
# tests/fakes.py
"""facade/use case 테스트용 인메모리 테스트 더블."""
from uuid import UUID

import numpy as np

from app.domain.models import Room
from app.domain.repository_interfaces import AbstractRoomRepository


class FakeRoomRepository(AbstractRoomRepository):
    def __init__(self) -> None:
        self.rooms: dict[UUID, Room] = {}

    async def save(self, room: Room) -> Room:
        self.rooms[room.id] = room
        return room

    async def find_by_id(self, room_id: UUID) -> Room | None:
        return self.rooms.get(room_id)

    async def update(self, room: Room) -> Room:
        self.rooms[room.id] = room
        return room

    async def delete(self, room_id: UUID) -> None:
        self.rooms.pop(room_id, None)


class FakeImageHandler:
    async def load(self, path: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)
```

```python
# tests/test_facade_flow.py
from uuid import uuid4

import pytest

from app.application.facades import ReconstructionFacade
from app.domain.models import RoomStatus
from app.domain.schemas import RoomRequest
from app.infrastructure.ai.strategies import MockRegistrationStrategy
from fakes import FakeImageHandler, FakeRoomRepository


@pytest.fixture()
def repo():
    return FakeRoomRepository()


@pytest.fixture()
def facade(repo):
    return ReconstructionFacade(
        registration_strategy=MockRegistrationStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )


def _request():
    return RoomRequest.model_validate({
        "roomId": str(uuid4()), "roomName": "거실", "userId": str(uuid4()),
        "imagePaths": ["/img/a.jpg", "/img/b.jpg"],
    })


@pytest.mark.asyncio
async def test_analyze_fills_projections_final_and_meta(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.PENDING_CORRECTION
    assert len(room.final_vertices) == 8 and len(room.final_edges) == 12
    assert room.recon_meta is not None and len(room.recon_meta["views"]) == 2
    # 투영점: image_index + source_vertex_id 보유, z=0
    final_ids = {v.id for v in room.final_vertices}
    assert len(room.ai_vertices) > 0
    for av in room.ai_vertices:
        assert av.image_index in (0, 1)
        assert av.source_vertex_id in final_ids
        assert av.z == 0.0
    # ai_edges 는 같은 뷰 투영점끼리만 연결
    proj_ids = {v.id for v in room.ai_vertices}
    view_of = {v.id: v.image_index for v in room.ai_vertices}
    assert len(room.ai_edges) > 0
    for ae in room.ai_edges:
        assert ae.start_vertex_id in proj_ids and ae.end_vertex_id in proj_ids
        assert view_of[ae.start_vertex_id] == view_of[ae.end_vertex_id]


@pytest.mark.asyncio
async def test_analyze_response_exposes_source_vertex_id(facade):
    resp = await facade.analyze(_request())
    assert all(v.source_vertex_id is not None for v in resp.ai_vertices)
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: FAIL — `ReconstructionFacade.__init__() got unexpected keyword` 또는 최종 assert 실패

(확인 완료: `pyproject.toml`에 `asyncio_mode = "auto"` 설정 + pytest-asyncio 설치됨 — `@pytest.mark.asyncio` 마커는 없어도 되지만 붙여도 무해.)

- [ ] **Step 3: 포트 docstring 갱신**

`app/domain/strategies/registration_base.py`의 `register` docstring Returns 절 교체:

```python
        Returns
        -------
        dict
            {
              "vertices": [{"id","x","y","z"}, ...],   # 공통 3D 좌표계 (world)
              "edges":    [{"start","end"}, ...],       # 3D vertex id 참조
              "views":    [{"image_index","vertex_id","x","y"}, ...],
                  # 3D vertex 의 뷰별 투영 — 원본 이미지 픽셀 좌표, 가시성 게이트 통과분만
              "meta":     {  # 수정본 3D lift 용 (없으면 None)
                "views": [{"image_index","extrinsic"(3x4),"intrinsic"(3x3),
                           "proc_hw":[H,W],"orig_hw":[H0,W0]}, ...],
                "floor_plane": {"n":[x,y,z],"d":float},   # n·X + d = 0
                "ceil_plane":  {"n":...,"d":...} | None,
                "v_up": [x,y,z],
              },
            }
            depth_maps/layouts 인자는 레거시 — 신규 구현은 images 만 사용한다.
```

- [ ] **Step 4: Facade 재작성 (analyze 부분 + 생성자)**

`app/application/facades/reconstruction_facade.py` — 생성자에서 depth/layout 제거, analyze 교체:

```python
import asyncio
from uuid import UUID, uuid4

from app.core.exceptions import RoomNotFoundError
from app.domain.models import Edge, Room, RoomStatus, Vertex
from app.domain.repository_interfaces import AbstractRoomRepository
from app.domain.schemas import RoomRequest, RoomResponse
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from app.domain.strategies.registration_base import AbstractRegistrationStrategy
from app.infrastructure.ai.mappers import LayoutMapper
from app.infrastructure.storage.image_handler import ImageHandler


class ReconstructionFacade:
    """클라이언트 요청을 받아 도메인 서비스와 AI 전략을 오케스트레이션한다."""

    def __init__(
        self,
        registration_strategy: AbstractRegistrationStrategy,
        room_repo: AbstractRoomRepository,
        image_handler: ImageHandler,
    ) -> None:
        self._registration = registration_strategy
        self._room_repo = room_repo
        self._image_handler = image_handler

    # ── Phase 1: VGGT 멀티뷰 3D 추론 + 뷰별 2D 투영 ─────────────────────────

    async def analyze(self, request: RoomRequest) -> RoomResponse:
        images = await asyncio.gather(
            *[self._image_handler.load(p) for p in request.image_paths]
        )
        images = list(images)

        result = await self._registration.register(images, [], [])
        final_v_dtos, final_e_dtos = LayoutMapper.map(result)

        final_vertices = [Vertex(id=v.id, x=v.x, y=v.y, z=v.z) for v in final_v_dtos]
        final_edges = [
            Edge(id=uuid4(), start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
            for e in final_e_dtos
        ]

        # 뷰별 투영 → ai_* (2D 오버레이). 투영점은 새 id + source_vertex_id(원본 3D).
        ai_vertices: list[Vertex] = []
        proj_id: dict[tuple[int, UUID], UUID] = {}  # (image_index, 3D id) → 투영점 id
        for pv in result.get("views", []):
            pid, src = uuid4(), UUID(pv["vertex_id"])
            ai_vertices.append(Vertex(
                id=pid, x=float(pv["x"]), y=float(pv["y"]), z=0.0,
                image_index=int(pv["image_index"]), source_vertex_id=src,
            ))
            proj_id[(int(pv["image_index"]), src)] = pid

        # 3D edge 를 각 뷰로 내림: 양 끝점이 같은 뷰에 투영된 경우만
        ai_edges: list[Edge] = []
        for e in final_e_dtos:
            for ii in {idx for idx, _ in proj_id}:
                a = proj_id.get((ii, e.start_vertex_id))
                b = proj_id.get((ii, e.end_vertex_id))
                if a is not None and b is not None:
                    ai_edges.append(Edge(id=uuid4(), start_vertex_id=a, end_vertex_id=b))

        room = Room(
            id=request.room_id,
            name=request.name,
            user_id=request.user_id,
            status=RoomStatus.PENDING_CORRECTION,
            image_paths=request.image_paths,
            ai_vertices=ai_vertices,
            ai_edges=ai_edges,
            final_vertices=final_vertices,
            final_edges=final_edges,
            recon_meta=result.get("meta"),
        )
        saved = await self._room_repo.save(room)
        return self._to_response(saved)
```

(`reconstruct_3d`/`get_room`/`_to_response`는 이 태스크에서는 그대로 두되, `reconstruct_3d` 안의 `self._depth`/`self._layout` 참조 때문에 임포트 에러가 나므로 **Task 7의 새 본문으로 함께 교체**해도 된다 — 그 경우 Task 7의 Step 3을 여기서 선반영하고 Task 7에서는 테스트만 추가.)

`_to_response`의 `vdto`에 `source_vertex_id` 추가:

```python
        def vdto(v: Vertex) -> VertexDTO:
            return VertexDTO(id=v.id, x=v.x, y=v.y, z=v.z,
                             image_index=v.image_index, source_vertex_id=v.source_vertex_id)
```

- [ ] **Step 5: DI 조립 갱신**

`app/core/dependencies.py`의 `get_reconstruction_facade`:

```python
async def get_reconstruction_facade(session: DBSession) -> ReconstructionFacade:
    return ReconstructionFacade(
        registration_strategy=_registration_strategy,
        room_repo=SQLRoomRepository(session),
        image_handler=_image_handler,
    )
```

`_depth_strategy`/`_layout_strategy` 인스턴스와 lifespan 로드는 **유지** (health 엔드포인트가 참조). facade에서만 빠진다.

- [ ] **Step 6: 통과 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: PASS (2개)

- [ ] **Step 7: 커밋**

```bash
git add app/domain/strategies/registration_base.py app/application/facades/reconstruction_facade.py app/core/dependencies.py tests/fakes.py tests/test_facade_flow.py
git commit -m "[feature] analyze — VGGT 1회 추론으로 3D final + 뷰별 2D 투영(ai_*) + recon_meta 저장"
```

---

### Task 7: Facade `reconstruct_3d` 재작성 (추론 없음, lift)

**Files:**
- Modify: `app/application/facades/reconstruction_facade.py`
- Test: `tests/test_facade_flow.py` (추가)

- [ ] **Step 1: 실패하는 테스트 추가** (`tests/test_facade_flow.py`에 append)

```python
from uuid import uuid4 as _uuid4

from app.core.exceptions import ModelInferenceError
from app.domain.models import Edge, Vertex


@pytest.mark.asyncio
async def test_reconstruct_uncorrected_keeps_ai_final(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    before = [(v.id, v.x, v.y, v.z) for v in room.final_vertices]

    out = await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.COMPLETED
    assert [(v.id, v.x, v.y, v.z) for v in room.final_vertices] == before
    assert len(out.final_vertices) == 8


@pytest.mark.asyncio
async def test_reconstruct_corrected_lifts_moves_deletes_adds(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    final_ids = {v.id for v in room.final_vertices}
    dropped_3d = room.final_vertices[0].id

    # 수정본: dropped_3d 의 투영은 전 뷰 제외(삭제), 나머지는 그대로(유지) + 추가점 1개
    corrected = [
        Vertex(id=_uuid4(), x=av.x, y=av.y, z=0.0,
               image_index=av.image_index, source_vertex_id=av.source_vertex_id)
        for av in room.ai_vertices if av.source_vertex_id != dropped_3d
    ]
    added = Vertex(id=_uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected.append(added)
    room.corrected_vertices = corrected
    room.corrected_edges = [Edge(id=_uuid4(),
                                 start_vertex_id=corrected[0].id,
                                 end_vertex_id=corrected[1].id)]
    room.is_corrected = True
    await repo.update(room)

    await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    out_ids = {v.id for v in room.final_vertices}
    assert dropped_3d not in out_ids                    # 삭제 반영
    assert len(out_ids - final_ids) == 1                # 추가점 1개 (새 id)
    assert len(room.final_edges) == 1                   # 엣지는 수정본 기준 전면 재구성
    assert room.status == RoomStatus.COMPLETED


@pytest.mark.asyncio
async def test_reconstruct_corrected_without_meta_raises(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    room.is_corrected = True
    room.corrected_vertices = list(room.ai_vertices)
    room.recon_meta = None
    await repo.update(room)
    with pytest.raises(ModelInferenceError):
        await facade.reconstruct_3d(resp.id)
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: 신규 3개 FAIL (구 reconstruct가 registration 재실행 → final 교체 / meta 검증 없음)

- [ ] **Step 3: `reconstruct_3d` 교체**

```python
    # ── Phase 2: 수정본 3D lift (추론 없음) ─────────────────────────────────

    async def reconstruct_3d(self, room_id: UUID) -> RoomResponse:
        room = await self._room_repo.find_by_id(room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {room_id}")

        if room.is_corrected:
            if not room.recon_meta:
                raise ModelInferenceError(
                    "재구성 메타(recon_meta)가 없어 수정본을 3D 로 변환할 수 없습니다 — analyze 를 다시 실행하세요."
                )
            room.final_vertices, room.final_edges = lift_corrections(
                room.recon_meta,
                room.final_vertices,
                room.corrected_vertices,
                room.corrected_edges,
            )
        # 미수정: analyze 의 3D 결과(final_*)를 그대로 확정

        room.status = RoomStatus.COMPLETED
        updated = await self._room_repo.update(room)
        return self._to_response(updated)
```

임포트 추가/정리:

```python
from app.core.exceptions import ModelInferenceError, RoomNotFoundError
from app.domain.services.lift_service import lift_corrections
```

(구 reconstruct의 depth/layout/registration 재실행 코드와 `RoomStatus.RECONSTRUCTING` 중간 저장 삭제.)

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: PASS (5개)

- [ ] **Step 5: 커밋**

```bash
git add app/application/facades/reconstruction_facade.py tests/test_facade_flow.py
git commit -m "[feature] reconstruct — 추론 제거, 수정본(이동·삭제·추가) 3D lift 로 최종 확정"
```

---

### Task 8: SaveCorrection — `image_index`·`source_vertex_id` 보존

**Files:**
- Modify: `app/application/use_cases/save_correction.py`
- Modify: `app/domain/schemas/correction_schemas.py` (예시 JSON)
- Test: `tests/test_save_correction.py` (신규)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_save_correction.py
from uuid import UUID, uuid4

import pytest

from app.application.use_cases import CorrectionRequest, SaveCorrection
from app.domain.models import Room
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from fakes import FakeRoomRepository

SRC = UUID("10000000-0000-0000-0000-000000000001")


@pytest.mark.asyncio
async def test_correction_preserves_image_index_and_source_vertex_id():
    repo = FakeRoomRepository()
    room = Room()
    await repo.save(room)

    v_id = uuid4()
    req = CorrectionRequest(
        room_id=room.id,
        vertices=[VertexDTO(id=v_id, x=10.0, y=20.0, z=0.0,
                            image_index=1, source_vertex_id=SRC)],
        edges=[EdgeDTO(id=uuid4(), start_vertex_id=v_id, end_vertex_id=v_id)],
    )
    resp = await SaveCorrection(repo).execute(req)

    saved = repo.rooms[room.id].corrected_vertices[0]
    assert saved.image_index == 1
    assert saved.source_vertex_id == SRC
    assert resp.corrected_vertices[0].source_vertex_id == SRC
    assert repo.rooms[room.id].is_corrected is True
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_save_correction.py -v`
Expected: FAIL — `saved.image_index is None` (구 코드가 필드를 버림)

- [ ] **Step 3: 구현**

`save_correction.py`의 `execute` 내 vertex 변환 교체:

```python
        room.corrected_vertices = [
            Vertex(id=v.id, x=v.x, y=v.y, z=v.z,
                   image_index=v.image_index, source_vertex_id=v.source_vertex_id)
            for v in req.vertices
        ]
```

`_to_response`의 corrected/ai VertexDTO 생성에 `source_vertex_id=v.source_vertex_id` 인자 추가 (총 3곳 — ai/corrected/final; final은 `image_index=v.image_index`도 함께 넘겨 일관화).

`correction_schemas.py` 예시 JSON의 vertices 항목에 `"sourceVertexId"` 추가 (Spring 계약 문서화):

```python
                "vertices": [
                    {"id": "aaaaaaaa-0000-0000-0000-000000000001", "x": 120.0, "y": 365.0, "z": 0.0,
                     "imageIndex": 0, "sourceVertexId": "10000000-0000-0000-0000-000000000001"},
                    {"id": "aaaaaaaa-0000-0000-0000-000000000002", "x": 640.0, "y": 900.0, "z": 0.0,
                     "imageIndex": 0, "sourceVertexId": None},
                ],
```

(edges 예시는 기존 유지하되 startVertexId/endVertexId 가 위 두 id를 가리키게 축소.)

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_save_correction.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add app/application/use_cases/save_correction.py app/domain/schemas/correction_schemas.py tests/test_save_correction.py
git commit -m "[feature] correction — image_index/source_vertex_id 보존 (2D→3D lift 전제)"
```

---

### Task 9: VggtReconModel — 뷰별 투영 + meta 출력

**Files:**
- Create: `models/vggt_recon/projection.py`
- Modify: `models/vggt_recon/model.py`
- Test: `tests/test_vggt_projection.py` (신규 — GPU 불필요)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_vggt_projection.py
import numpy as np

from models.vggt_recon.projection import project_corners_to_views

_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_C = np.array([2.0, -5.0, 1.25])
EXTR = np.hstack([_R, (-_R @ _C).reshape(3, 1)])[None]          # (1,3,4)
INTR = np.array([[[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]])  # (1,3,3)


def test_visible_corner_projected_and_scaled():
    verts = [{"id": "v1", "x": 0.0, "y": 0.0, "z": 0.0}]
    views = project_corners_to_views(verts, EXTR, INTR, (480, 640), [(960, 1280)])
    assert len(views) == 1
    pv = views[0]
    assert pv["image_index"] == 0 and pv["vertex_id"] == "v1"
    # proc (u=120, v=365) → 원본 2배 스케일
    assert pv["x"] == 240.0 and pv["y"] == 730.0


def test_behind_camera_and_out_of_frame_gated():
    verts = [
        {"id": "behind", "x": 2.0, "y": -10.0, "z": 1.25},   # 카메라 뒤
        {"id": "off", "x": 100.0, "y": 1.0, "z": 0.0},        # 프레임 밖
    ]
    views = project_corners_to_views(verts, EXTR, INTR, (480, 640), [(480, 640)])
    assert views == []
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_vggt_projection.py -v`
Expected: FAIL — `ModuleNotFoundError: models.vggt_recon.projection`

- [ ] **Step 3: `projection.py` 구현**

```python
# models/vggt_recon/projection.py
"""3D 코너 → 뷰별 픽셀 투영 (VGGT proc 해상도 → 원본 이미지 좌표 복원).

주의: VGGT 전처리(load_and_preprocess_images)가 crop/pad 를 쓰면 축별 선형 스케일은
근사다 — v1 은 단순 (orig/proc) 축별 스케일로 복원한다 (스펙의 알려진 제약).
"""
import numpy as np


def project_corners_to_views(
    verts: list[dict],
    extr: np.ndarray,        # (N,3,4) cam-from-world
    intr: np.ndarray,        # (N,3,3)
    proc_hw: tuple[int, int],
    orig_hws: list[tuple[int, int]],
) -> list[dict]:
    """[{"id","x","y","z"}] → [{"image_index","vertex_id","x","y"}] (원본 픽셀, 가시성 게이트)."""
    H, W = proc_hw
    views: list[dict] = []
    for i in range(len(extr)):
        oh, ow = orig_hws[i]
        sx, sy = ow / W, oh / H
        for vt in verts:
            X = np.array([vt["x"], vt["y"], vt["z"]])
            x_cam = extr[i, :, :3] @ X + extr[i, :, 3]
            if x_cam[2] <= 1e-9:
                continue
            uv = intr[i] @ (x_cam / x_cam[2])
            u, v = float(uv[0]), float(uv[1])
            if not (0.0 <= u < W and 0.0 <= v < H):
                continue
            views.append({"image_index": i, "vertex_id": vt["id"], "x": u * sx, "y": v * sy})
    return views
```

- [ ] **Step 4: `model.py` 통합**

`models/vggt_recon/model.py` 수정:

1. import 추가: `from .projection import project_corners_to_views`
2. 빈 반환 3곳(`return {"vertices": [], "edges": []}`)을 전부 다음으로 교체:

```python
            return {"vertices": [], "edges": [], "views": [], "meta": None}
```

3. `reconstruct` 끝부분(`return self._to_layout(corners3d, v_up)`)을 교체:

```python
        layout = self._to_layout(corners3d, v_up)
        orig_hws = [(int(im.shape[0]), int(im.shape[1])) for im in images]
        layout["views"] = project_corners_to_views(
            layout["vertices"], V["extr"], V["intr"], (H, W), orig_hws
        )
        layout["meta"] = {
            "views": [
                {
                    "image_index": i,
                    "extrinsic": V["extr"][i].tolist(),
                    "intrinsic": V["intr"][i].tolist(),
                    "proc_hw": [H, W],
                    "orig_hw": [orig_hws[i][0], orig_hws[i][1]],
                }
                for i in range(N)
            ],
            "floor_plane": {"n": n_f.tolist(), "d": float(d_f)},
            "ceil_plane": ({"n": cr[0].tolist(), "d": float(cr[1])} if cr else None),
            "v_up": v_up.tolist(),
        }
        return layout
```

주의: `V`는 `with tempfile...` 블록에서 만든 `run_vggt` 결과 — `extr`/`intr` 키가 이미 있다. `reconstruct` 초반의 `imgs, WP = V["images"], V["world_points"]` 근처 스코프에서 `V`가 계속 살아있는지 확인 (현재 코드 기준 살아있음).

4. `tests/test_vggt_recon.py`에서 `reconstruct` 반환 dict의 키를 검증하는 부분이 있으면 `views`/`meta` 포함으로 갱신.

- [ ] **Step 5: 통과 확인**

Run: `poetry run pytest tests/test_vggt_projection.py tests/test_vggt_recon.py -v`
Expected: PASS (GPU 없는 환경이면 test_vggt_recon 의 GPU 테스트는 기존 skip 규칙 그대로)

- [ ] **Step 6: 커밋**

```bash
git add models/vggt_recon/projection.py models/vggt_recon/model.py tests/test_vggt_projection.py tests/test_vggt_recon.py
git commit -m "[feature] VggtReconModel — 3D 코너 뷰별 투영(views) + 카메라/평면 meta 출력"
```

---

### Task 10: 문서·정리·전체 검증

**Files:**
- Modify: `app/interfaces/api/v1/endpoints.py` (docstring/summary만)
- Modify: `CLAUDE.md` (파이프라인 설명 갱신)
- Modify: `tests/test_mock_models.py` (잔여 구계약 참조 정리 — Task 4에서 못 잡은 것)

- [ ] **Step 1: 엔드포인트 문서 갱신** (`app/interfaces/api/v1/endpoints.py` — 로직 변경 없음)

- `analyze_room` docstring: "depth + layout 분석" → "VGGT 멀티뷰 3D 추론 후 각 이미지에 투영한 2D vertices/edges(`ai_*`, `sourceVertexId` 포함)와 3D 초기값(`final_*`)을 반환합니다."
- `save_correction` docstring 끝에: "vertices 는 `imageIndex` 와 `sourceVertexId`(새 점은 null)를 반드시 포함해야 reconstruct 에서 3D 반영이 가능합니다."
- `reconstruct_room` docstring: "depth map + layout을 결합해 …" → "재추론 없이 사용자 수정본(이동·삭제·추가)을 저장된 카메라/평면으로 3D lift 해 `final_vertices/edges`를 확정합니다. 수정본이 없으면 analyze 의 3D 결과를 그대로 확정합니다."

- [ ] **Step 2: CLAUDE.md 갱신**

"2-Phase 파이프라인" 절을 실제 흐름에 맞게 교체:

```markdown
**2-Phase 파이프라인:**
1. **Phase 1 — 멀티뷰 3D 추론** (`POST /api/v1/rooms/analyze`): registration 전략(mock/vggt)이 N뷰 → 공통 3D 코너/엣지(`final_*` 초기값) + 각 이미지에 투영한 2D 점·선(`ai_*`, `source_vertex_id`로 3D와 연결) + 카메라/평면 메타(`recon_meta`)를 생성
2. **사용자 수정** (`PATCH /rooms/{room_id}/correction`): 2D 이미지 위에서 점 이동·삭제·추가 (`image_index`/`source_vertex_id` 왕복 필수)
3. **Phase 2 — 수정본 3D lift** (`POST /rooms/{room_id}/reconstruct`): 재추론 없음 — 깊이 보존 역투영(이동)·전뷰 삭제 시 제거·ray∩평면(추가)으로 `final_*` 확정 (`app/domain/services/lift_service.py`)
```

`LAYOUT_STRATEGY` 설명에 한 줄 추가: "(현재 analyze 경로에서는 미사용 — health 체크용 로드만 유지)".

- [ ] **Step 3: 전체 테스트 + lint**

```bash
poetry run pytest
poetry run ruff check .
poetry run mypy app
```

Expected: 사전 존재 실패(Mock determinism 2개) 외 전부 PASS. ruff/mypy 신규 위반 0. mypy 기존 위반이 있으면 신규 파일 관련만 수정.

- [ ] **Step 4: 메모리/이슈 기록**

`(local memory)`에 항목 추가: "sourceVertexId/imageIndex 가 correction 계약에 추가됨 (2026-07-03) — Spring RoomDto 반영 필요".

- [ ] **Step 5: 커밋**

```bash
git add app/interfaces/api/v1/endpoints.py CLAUDE.md tests/
git commit -m "[docs] 파이프라인 문서 갱신 — VGGT 선행 추론 + 수정본 3D lift"
```

---

## 실행 순서 요약

1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10. (Task 6 Step 4의 괄호 참고: 6에서 facade 파일을 전면 교체할 경우 Task 7 Step 3을 선반영하고 7은 테스트만.)

## 알려진 제약 (스펙 승계)

- VGGT 전처리 crop/pad 시 축별 선형 스케일 복원은 근사 (v1 허용).
- 추가점은 천장/바닥 평면 위만 보장 (벽면 스냅 없음).
- 기존 dev DB는 컬럼 2개 수동 추가 또는 재생성 필요 (Task 2 Step 5).
