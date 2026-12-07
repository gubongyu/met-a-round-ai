# 수평면 평탄화 보정 (바닥 무조건 · 천장 조건부) — 설계

- 날짜: 2026-07-17
- 대상: Phase 2 3D 확정(`reconstruct_3d`) 후처리
- 브랜치: `feature/11-port-best-singleview--multiview-strategies-to-ai-server`

## 배경 / 문제

Phase 2(`POST /api/v1/rooms/{room_id}/reconstruct`)는 재추론 없이 `final_*` 3D 코너를
확정한다. registration 전략(vggt/hybrid_consensus)이 낸 바닥(BC)·천장(TC) 코너는
평면 적합·투영 오차로 **같은 수평면에 정확히 놓이지 않고 높이가 흩어질 수 있다**.
방의 바닥은 실제로 평평하다는 강한 사전지식이 있으므로, 이를 후처리로 강제하면 3D
결과의 품질이 올라간다. 천장도 대개 평평하지만 볼트·경사·단차 천장이 존재하므로
**높이차가 급격하지 않을 때만** 평탄화한다.

기존 `manhattan_snap`(`app/domain/services/manhattan_service.py`)은 이미 높이 스냅을
일부 수행하지만 (1) **수정본(`is_corrected`) 경로에서만** 실행되고 (2) 바닥·천장 평면이
둘 다 있을 때만 최근접 스냅한다. 이 설계는 **미수정·수정 both** 경로에서 항상 바닥을
평탄화(가정)하고 천장을 조건부 평탄화하는 전용 단계를 추가한다.

## 목표 / 비목표

**목표**
- 바닥 코너를 recon_meta 바닥 평면 높이로 **무조건** 평탄화.
- 천장 코너를 높이 spread가 방 높이의 15% 이하일 때만 천장 평면 높이로 평탄화.
- 미수정·수정 both 경로에 일관 적용.
- recon_meta/평면 부재(mock 등)에서 안전한 no-op.

**비목표 (YAGNI)**
- 벽 수직성 재보정, 엣지 변경, 천장 무조건 평탄화, 새 검출/추론.

## 설계

### 새 도메인 서비스 — `app/domain/services/level_service.py`

```python
def flatten_levels(
    recon_meta: dict,
    vertices: list[Vertex],
    *,
    floor_gate_frac: float = 0.25,
    ceil_flat_frac: float = 0.15,
) -> list[Vertex]:
    ...
```

프레임워크 비의존 순수 함수. `manhattan_service`와 동일한 `v_up`/`_plane_height`
관례를 따른다(높이 = `X·v_up`, 평면 높이 = 평면을 v_up 축으로 투영한 스칼라).

### 알고리즘

1. `recon_meta`가 falsy 이거나 `floor_plane` 이 없으면 → `vertices` 그대로 반환(no-op).
2. `v_up` 정규화(노름 0 이면 no-op). `h_floor = _plane_height(floor_plane, v_up)`.
   바닥 평면이 수평이 아니면(`|n·v_up| < 0.5`, `_plane_height`가 None) → no-op.
3. 코너별 높이 `h_i = X_i · v_up` 계산. 수평 성분으로 수평 extent 계산
   (`manhattan_snap`과 동일한 e1/e2 프레임 사용, 단일-평면 gate 용).
4. `h_ceil = _plane_height(ceil_plane, v_up)` — `ceil_plane`이 있고 수평일 때만, 없으면 None.
5. **분류** (각 코너 floor / ceiling / untouched):
   - `h_ceil` 있음: `|h_i − h_floor| ≤ |h_i − h_ceil|` → **floor**, 아니면 **ceiling**.
   - `h_ceil` 없음: `|h_i − h_floor| < floor_gate_frac × extent` → **floor**, 그 외 **untouched**.
6. **바닥 (무조건 평탄)**: floor 코너를 `X'_i = X_i − (h_i − h_floor)·v_up` 로 스냅
   (v_up 방향 성분만 `h_floor`로, 수평 위치 보존).
7. **천장 (조건부 평탄)** — `h_ceil` 있고 ceiling 코너가 1개 이상일 때:
   - `spread = max(h_ceiling) − min(h_ceiling)`, `room_h = |h_ceil − h_floor|`.
   - `room_h > 0` 이고 `spread ≤ ceil_flat_frac × room_h` → ceiling 코너를 `h_ceil`로 스냅.
   - 아니면 ceiling 코너 **보존**(볼트·경사·단차 천장).
8. 각 출력 `Vertex`는 `id`·`image_index`·`source_vertex_id` 보존, 수정된 x/y/z 만 반영.
   엣지는 이 함수가 다루지 않는다(호출부에서 그대로 전달).

### 배치 — `app/application/facades/reconstruction_facade.py::reconstruct_3d`

- **수정본(`is_corrected`)**: `lift_corrections` → `manhattan_snap` → **`flatten_levels`**.
  manhattan 의 수평축 스냅은 유지하고 그 위에 수평면 평탄을 얹는다.
- **미수정**: 확정 전 `room.final_vertices` 에 **`flatten_levels`** 적용.
  `recon_meta` 가 None(mock)이면 함수가 no-op 이므로 무조건 호출해도 안전.

## 데이터 흐름

```
reconstruct_3d(room_id)
  ├─ is_corrected:  lift_corrections → manhattan_snap → flatten_levels → final_*
  └─ 미수정:                                            flatten_levels → final_*
```

`flatten_levels` 입력: `recon_meta`(floor_plane/ceil_plane/v_up), `final_vertices`.
출력: 높이만 조정된 `list[Vertex]`(개수·id·순서·엣지 불변).

## 엣지 케이스 / 에러 처리

- `recon_meta` None / `floor_plane` 없음 / 바닥 평면 비수평 → no-op.
- `ceil_plane` 없음 또는 비수평 → 바닥만 처리, 천장 손대지 않음.
- 코너 < 1 → 그대로 반환.
- `room_h == 0` (바닥≈천장, 비정상) → 천장 평탄 건너뜀(0 나눗셈 회피).
- 좌표 스케일 무관: 천장 임계는 방 높이 상대 비율(15%)이라 VGGT 정규화 좌표에서도 안정.

## 테스트 (`tests/`)

1. 바닥 코너가 여러 높이 → 전부 `h_floor` 로 평탄, 수평(x/y) 보존.
2. 천장 spread < 15%×방높이 → `h_ceil` 로 평탄.
3. 천장 spread > 15%×방높이 → 천장 코너 보존(볼트 천장).
4. `recon_meta=None` / `floor_plane` 없음 → 입력 그대로(no-op).
5. 바닥 평면만 존재 → gate 안쪽 코너만 바닥 스냅, 천장 미변경.
6. `id`·`image_index`·`source_vertex_id`·엣지 보존.

## 파라미터 기본값

| 이름 | 기본값 | 의미 |
|---|---|---|
| `floor_gate_frac` | 0.25 | 천장 평면 부재 시 바닥 코너 분류 gate (수평 extent 상대) — manhattan 관례 |
| `ceil_flat_frac` | 0.15 | 천장 평탄화 허용 spread (방 높이 상대) |
