# 바닥 footprint 천장 정렬 확장 + 아웃라인 재생성 — 설계

## 목적

Phase 2 3D 확정의 **마지막 보정 단계**에서, 바닥 footprint 면적이 천장보다 작으면
각 바닥 코너를 수직 짝 천장 코너의 수평 위치로 스냅해 바닥을 천장 크기로 확장한다.
가구 가림으로 바닥 코너(BC)가 안쪽으로 당겨져 바닥이 천장보다 작아지는 전형적
재구성 오류를 보정하는 게 목적이다. 확장으로 바닥 코너가 이동하므로 **바닥 아웃라인
엣지도 재생성**한다.

## 배경 / 현재 파이프라인

`reconstruction_facade.reconstruct_3d` 는 다음 순서로 3D 를 확정한다:

1. (수정 시) `lift_corrections` — 2D 수정본 → 3D 역투영
2. (수정 시) `manhattan_snap` — 맨해튼 가설 스냅
3. `flatten_levels` — 바닥 무조건·천장 조건부 수평면 평탄화 (both 경로 공통)

본 작업은 3 다음에 **새 마지막 단계**를 추가한다.

## 좌표계 관례 (기존과 동일)

`manhattan_service` / `level_service` 와 동일:
- `v_up` = `recon_meta["v_up"]` 정규화. 코너 높이 `h = p·v_up`, 수평 성분 `hor = p - h·v_up`.
- 평면 높이 `_plane_height(plane, v_up, centroid_h)` — 법선이 v_up 과 45° 이상이면 None.
- 수평 프레임 `e1 = v_up×ref`, `e2 = v_up×e1` — 무게중심 기준 각도·면적 계산용.

## 새 함수

`app/domain/services/level_service.py`:

```python
def expand_floor_to_ceiling(
    recon_meta: dict[str, Any] | None,
    vertices: list[Vertex],
    edges: list[Edge],
) -> tuple[list[Vertex], list[Edge]]:
    ...
```

### 알고리즘

1. **가드**: `recon_meta` 없음 / `floor_plane` 없음 / `ceil_plane` 없음(높이 None) /
   코너 < 3 → `(vertices, edges)` 원본 그대로 반환(no-op).
2. **분류**: `flatten_levels` 와 동일하게 각 코너를 바닥/천장 nearest-level 로 분류
   (`|h - h_floor| <= |h - h_ceil|` → 바닥). ceil 높이가 있어야 하므로 없으면 no-op.
3. **면적 게이트**: 바닥 코너 수평점·천장 코너 수평점을 각각 무게중심 기준 각도
   정렬 후 shoelace 면적 계산. `floor_area < ceil_area` 가 **아니면 완전 no-op**
   (vertices·edges 둘 다 원본). 바닥/천장 코너가 각각 3개 미만이면 면적 미정의 → no-op.
4. **짝짓기**: `edges` 중 **한 끝이 바닥·다른 끝이 천장인 엣지 = 수직 벽** →
   `floor_id -> ceil_id` 매핑. 한 바닥 코너에 후보 천장이 여럿이면 **수평 거리 최근접**
   천장을 선택.
5. **스냅**: 짝이 있는 바닥 코너만 이동 — 새 위치 = 천장 코너의 **수평 성분**
   (`ceil_hor`) + 바닥 코너의 **높이 성분**(`h_floor_corner · v_up`). 즉 수평은
   천장에서, 높이는 바닥 유지. 짝 없는 바닥 코너·모든 천장 코너는 원본 위치 보존.
6. **바닥 아웃라인 재생성**:
   - 기존 엣지 중 **양 끝이 모두 바닥 코너**인 엣지 = 옛 바닥 아웃라인 → 제거.
   - 이동된 바닥 코너 수평점을 무게중심 기준 각도 정렬 → 인접 코너 **순환(cycle)**
     연결한 새 엣지(신규 uuid) 추가. 바닥 코너 < 3 이면(정상 게이트 통과 시 불가)
     아웃라인 생략.
   - 천장 아웃라인 엣지·수직 벽 엣지(TC↔BC)는 **id 그대로 보존**.
7. id/순서/메타 보존한 새 `Vertex` 리스트와 갱신된 `Edge` 리스트 반환.

## 배선

`reconstruction_facade.reconstruct_3d`, `flatten_levels` 호출 **직후**:

```python
room.final_vertices = flatten_levels(room.recon_meta, room.final_vertices)
room.final_vertices, room.final_edges = expand_floor_to_ceiling(
    room.recon_meta, room.final_vertices, room.final_edges
)
```

## 불변식

- 게이트 미통과(recon_meta 없음 / 평면 없음 / floor_area ≥ ceil_area) → vertices·edges 완전 원본.
- 천장 코너·짝 없는 바닥 코너의 위치 불변.
- 스냅된 바닥 코너의 **높이(v_up 성분) 불변** — 수평만 이동.
- 천장 아웃라인·수직 벽 엣지 id 불변.

## 한계 (명시)

각도 정렬 아웃라인·shoelace 면적은 **볼록에 가까운 방** 가정. L자형 등 오목 방은
순서가 틀어질 수 있으나 이는 `flatten_levels`/`manhattan_service` 의 기존 가정과 일치한다.

## 테스트 (`tests/test_level_service.py` 확장)

- (a) 작은 바닥 정사각형 + 큰 천장 정사각형 + 수직 엣지 → 바닥이 천장 수평위치로
  확장, 바닥 면적 = 천장 면적, 바닥 높이 보존.
- (b) `floor_area >= ceil_area` → vertices·edges 완전 no-op.
- (c) 짝(수직 엣지) 없는 바닥 코너 → 위치 보존.
- (d) `recon_meta` None / 평면 없음 → no-op.
- (e) 스냅된 바닥 코너의 z(높이) 보존 확인.
- (f) 확장 후 옛 바닥-바닥 엣지 제거·각도순 순환 엣지 생성.
- (g) 천장 아웃라인·수직 엣지 id 보존.
