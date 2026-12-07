# VGGT 선행 추론 + 2D 수정 → 3D lift 파이프라인 설계

날짜: 2026-07-03
브랜치: `feature/8-integrate-experimental-3d-reconstruction-models-and-pipelines`

## 목표

- **Phase 1(`POST /analyze`)에서 VGGT를 실행**해 3D 구조 코너를 추론하고, 이를 각 이미지에 투영한 2D 점·선을 첫 응답으로 반환한다 (사용자는 2D 이미지 위에서 점을 본다).
- **사용자 수정은 2D 이미지 위에서** 일어난다 (이동·삭제·추가 모두 지원).
- **Phase 2(`POST /reconstruct`)는 재추론 없이** 사용자 수정본을 3D로 lift 해 최종 결과를 만든다. 수정이 없으면 analyze의 AI 3D 결과를 그대로 final로 쓴다.

## 변경 전/후 흐름 비교

| 단계 | 기존 | 변경 후 |
|---|---|---|
| analyze | HAWP/tcmax 2D layout + depth → `ai_vertices`(2D) | **VGGT 1회** → 3D 코너(`final_*` 초기값) + 뷰별 2D 투영(`ai_*`) + 카메라/평면 메타 저장. HAWP/depth 호출 제거 |
| correction | 2D 수정본 저장 | 동일 (단, `source_vertex_id` 왕복 추가) |
| reconstruct | 원본 이미지로 registration 재실행(수정본 무시) | **추론 없음** — 수정본을 역투영/평면교차로 3D lift → `final_*`. 미수정이면 analyze 결과 유지 |

## 1. 데이터 모델 / 계약 변경

### VertexDTO / Vertex / DB

- `source_vertex_id: UUID | None` 필드 추가.
  - analyze의 2D 투영점: 자신의 3D 원본 vertex id.
  - `final_vertices`(3D): `None`.
  - correction 요청의 vertex: 이동된 점은 원래 `source_vertex_id` 유지, **새로 추가한 점은 `null`**.
- 투영점 자체는 각자 새 UUID를 갖는다 (한 3D 점이 여러 뷰에 투영되므로 PK 충돌 회피).
- **Spring DTO 계약 변경 필요** — correction 요청/analyze 응답에 `source_vertex_id`(camelCase: `sourceVertexId`) 추가. 기존 계약 불일치 이슈에 항목 추가.
- **correction 요청 vertex는 `image_index` 필수** — 어느 뷰 카메라로 역투영할지 결정. 현재 `SaveCorrection`이 `Vertex(id, x, y, z)`만 저장하며 `image_index`를 버리므로, `image_index`·`source_vertex_id`를 함께 보존하도록 수정한다.

### Room 재구성 메타 (내부용, 응답 미노출)

새 JSON 컬럼(예: `recon_meta`)에 저장:

```json
{
  "views": [{"image_index": 0, "extrinsic": [[...3x4...]], "intrinsic": [[...3x3...]],
             "proc_hw": [H, W], "orig_hw": [H0, W0]}],
  "floor_plane": {"n": [x,y,z], "d": 0.0},
  "ceil_plane":  {"n": [x,y,z], "d": 0.0},
  "v_up": [x,y,z]
}
```

- `proc_hw`/`orig_hw`: VGGT 처리 해상도 ↔ 원본 이미지 픽셀 좌표 스케일 복원용.
- `ceil_plane`은 VGGT가 천장 평면 적합에 실패하면 `null` 가능 → 추가점 lift 시 천장 방향 ray는 거부(로그 경고).

## 2. Registration 포트 계약 확장

`AbstractRegistrationStrategy.register` 반환 dict:

```python
{
  "vertices": [{"id", "x", "y", "z"}, ...],          # world 3D (기존)
  "edges":    [{"start", "end"}, ...],                # 기존
  "views":    [{"image_index": int, "vertex_id": str, # 3D vertex 참조
                "x": float, "y": float}, ...],        # 원본 이미지 픽셀 좌표
  "meta":     { ...위 recon_meta 형식... }
}
```

- `views`: 각 3D vertex의 뷰별 투영. 가시성 게이트(카메라 전방 + 이미지 경계 내) 통과분만.
- mock 구현도 같은 계약을 따른다 (아래 §6).

## 3. `models/vggt_recon` 확장

- `runner.run_vggt`가 이미 extr/intr을 반환 → `model.py reconstruct`가 이를 소비해:
  1. 3D 코너를 각 뷰에 투영: `x_cam = extr @ [X,1]`, `uv = intr @ x_cam / z` (z>0 게이트), `proc→orig` 스케일 복원, 경계 클립 게이트.
  2. floor/ceil 평면(n, d)과 `v_up`, 카메라를 `meta`로 노출 (이미 내부 계산됨 — §④ fit_plane_ransac 결과 재사용).
- 반환 형식을 §2 계약으로 확장.

## 4. `analyze` (ReconstructionFacade)

1. 이미지 로드 (기존).
2. `registration.register(images, [], [])` 1회 → §2 결과.
3. `final_vertices/final_edges` ← 3D vertices/edges (초기값).
4. `ai_vertices` ← views: `Vertex(id=uuid4(), x=u, y=v, z=0.0, image_index=i, source_vertex_id=vertex_id)`.
5. `ai_edges` ← 3D edge 중 양 끝점이 같은 뷰에 투영된 것만, 그 뷰의 투영점 id로 연결.
6. `recon_meta` 저장. status = `PENDING_CORRECTION`.
7. **HAWP/tcmax layout·depth 호출 제거** (전략 코드·설정은 유지, analyze 경로에서만 빠짐).

에러: VGGT 실패 → `ModelInferenceError` → 502 (기존 매핑).

## 5. `reconstruct` — 수정본 3D lift (추론 없음)

`is_corrected=False`: analyze의 `final_*` 유지, status만 `COMPLETED`.

`is_corrected=True`:

1. **이동** (`source_vertex_id` 있음): 원본 3D 점 X의 해당 뷰 카메라 깊이 `z = (extr @ [X,1]).z`를 보존한 채, 수정된 픽셀 (u,v)를 역투영 → 새 3D. 같은 3D 점이 여러 뷰에서 수정되면 결과 평균.
2. **삭제**: 어떤 3D 점의 투영이 수정본에서 **모든 뷰에서 사라졌으면** 그 3D 점과 연결 엣지 제거. 일부 뷰에 남아 있으면 유지 (남은/수정된 투영으로 좌표 계산).
3. **추가** (`source_vertex_id=null`): 픽셀 ray를 world로 변환, `ray·v_up > 0`이면 천장 평면, `< 0`이면 바닥 평면과 교차 → 3D lift. 해당 평면이 없거나 교차 불가(ray가 평면과 평행 등)면 그 점은 건너뛰고 경고 로그.
4. **엣지**: `corrected_edges`를 2D vertex → 3D vertex 매핑으로 변환, 중복 제거해 `final_edges` 전면 재구성 (사용자 선 편집이 권위. AI 엣지는 버림).
5. status = `COMPLETED`.

수치 유의점: 역투영·평면교차는 `recon_meta`의 float 직렬화 값 사용 — 순수 numpy, GPU 불필요.

## 6. Mock / CI

mock registration을 §2 계약으로 확장:
- 결정적 3D 박스(8코너) + 단순 pinhole 카메라(뷰별 고정 pose)로 투영·`meta` 생성.
- CI(GPU 없음)에서 analyze→correction→reconstruct 전 흐름과 역투영 로직 테스트 가능.

## 7. 테스트

- **단위 (순수 numpy)**: 투영↔역투영 round-trip (3D→2D→깊이보존 역투영→원래 3D 복원), ray∩평면 lift, `v_up` 부호에 의한 평면 선택.
- **facade 흐름**: analyze가 `ai_*`(투영)+`final_*`(3D)+meta를 채움 / reconstruct 미수정 시 final 유지 / 이동·삭제·추가 각각 반영 / 엣지 재구성.
- **mock e2e**: 전 흐름 GPU-free.

## 범위 제외 / 알려진 제약

- 추가점의 **벽면 위치 정보는 없음** — 천장/바닥 평면 위라는 것만 보장. 벽 평면 스냅은 추후.
- 수정본 검증(엣지가 유효한 vertex를 가리키는지 등)은 기본적인 id 존재 확인만.
- 배치/비동기(arq) 경로는 이번 범위 아님 — 동기 facade 경로만.
- analyze 응답 시간에 VGGT forward 포함 (사용자 확인됨).

## 승인 이력

- 미수정 방 reconstruct → AI 3D 그대로 final (사용자 선택)
- 2D 오버레이 = VGGT 3D의 뷰별 투영 (사용자 선택)
- analyze에서 HAWP/depth 제거 (사용자 승인)
- 2D↔3D 연결 = `source_vertex_id` (사용자 요구)
- 이동=깊이 보존 역투영, 추가/삭제 지원 (사용자 선택)
- 삭제 규칙 "모든 뷰에서 삭제 시 3D 제거" + Spring 계약 변경 포함 최종 승인 (2026-07-03)
