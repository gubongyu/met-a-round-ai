# 모서리(edge) 추론·저장 흐름

> analyze(Phase 1) → 사용자 수정 → reconstruct(Phase 2) 를 거치며 edge 가 어떻게
> 생성되고 좌표계를 바꾸며 DB 에 저장되는지 정리한다.

---

## 데이터 계약 — edge 란 무엇인가

모든 AI 구현이 공통으로 따르는 dict 계약:

```python
"edges": [{"start": <vertex UUID>, "end": <vertex UUID>}, ...]
```

edge 는 **정점 두 개를 잇는 참조**일 뿐 자체 좌표가 없다. 좌표는 양 끝 vertex 가 갖는다.
도메인 모델(`app/domain/models/edge.py`)도 동일 — `id / start_vertex_id / end_vertex_id` 전부 UUID.

## 추론 — 어떻게 생성되나 (전략별)

- **단일뷰 2D 와이어프레임** (`models/hawp_corner/wireframe.py:build_edges`): HAWP 구조선 위에
  코너를 정사영해 `dist`(14px) 이내인 것만 그 선 위로 인정 → 파라미터 t 순 정렬 → **인접 쌍만** 연결.
- **멀티뷰 3D** (`models/hybrid_consensus/model.py:_build_edges`, hybrid/vggt 공용):
  - (a) 수직 모서리 — TC↔BC 를 `v_up` 직교평면 투영거리 최소 쌍으로 greedy 매칭(각 TC 당 최대 1 BC, `r3d*2` 이내)
  - (b) 수평 아웃라인 — TC 끼리·BC 끼리 주성분(SVD 1축) 순 정렬 인접 연결(천장/바닥 윤곽)

## 라이프사이클 (source 3종)

| source | 생성 시점 | 좌표계 |
|---|---|---|
| `final` (3D 원본) | analyze registration 결과 | 3D metric |
| `ai` (2D 투영) | analyze 시 3D→2D 하강 (양끝이 같은 뷰에 투영된 edge만) | 2D (z=0) |
| `corrected` (2D 수정) | 사용자 PATCH correction | 2D |
| `final` (재작성) | reconstruct lift 시 corrected 를 corr2d→3d 매핑·dedup 후 재확정 | 3D metric |

---

## ASCII 흐름도

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  Phase 1: analyze                          Phase 2: reconstruct               │
└─────────────────────────────────────────────────────────────────────────────┘

  [AI 추론]                          [사용자 수정]              [3D lift 재확정]
      │                                   │                          │
      ▼                                   ▼                          ▼
 registration.register()          PATCH .../correction        reconstruct()
 → dict{"edges":[{start,end}]}    → corrected_edges (2D)       lift_service
      │                                   │                    corr2d→3d 매핑
      │  LayoutMapper.to_edge_dtos        │                    dedup·미지제거
      ▼                                   │                          │
 final_e_dtos (3D EdgeDTO)                │                          ▼
      │                                   │                   final_edges (3D, 재작성)
      │  facade: 3D→2D 하강                │
      │  (양끝이 같은 뷰에                  │
      │   투영된 edge만)                   │
      ▼                                   ▼
 ┌──────────────┐                  ┌──────────────┐
 │  ai_edges    │ (2D 투영)        │corrected_edges│ (2D 수정)
 │  final_edges │ (3D 원본)        └──────────────┘
 └──────────────┘
      │                                   │                          │
      └───────────────────┬───────────────┴──────────────────────────┘
                          ▼
              ┌───────────────────────────────┐
              │   Room 도메인 객체 (edge 3종)   │
              │   ai_edges / corrected / final │
              └───────────────────────────────┘
                          │
                          │  room_repository._build_edge_orms()
                          │  ── 3종을 flatten + source 태그 부착 ──
                          ▼
       ┌──────────────────────────────────────────────────┐
       │ [EdgeORM(source=AI)      for e in ai_edges]        │
       │ [EdgeORM(source=CORRECTED)for e in corrected_edges]│
       │ [EdgeORM(source=FINAL)   for e in final_edges]     │
       └──────────────────────────────────────────────────┘
                          │
                          │  저장 순서: vertices → edges (FK 제약 준수)
                          │  update 시: 기존 edge 삭제 후 재삽입
                          ▼
       ╔══════════════════════════════════════════════════╗
       ║                  DB: edges 테이블                  ║
       ╠══════════════════════════════════════════════════╣
       ║  PK  (id, source)          ← 3 버전 공존           ║
       ║  source   ai | corrected | final                  ║
       ║  room_id  ─ FK → rooms.id (CASCADE)               ║
       ║  start_vertex_id ┐                                ║
       ║  end_vertex_id   ┴─ 복합 FK → (vertices.id,source)║
       ║                     (edge.source = 양끝 정점.source)║
       ╚══════════════════════════════════════════════════╝
                          │
                          │  webhook/payload.py (외부 통지)
                          ▼
       pending_correction → roomDataJson {"aiVertices","aiEdges"}
       completed          → roomDataJson {"finalVertices","finalEdges"}
```

---

## Mermaid 흐름도

```mermaid
flowchart TD
    subgraph P1["Phase 1: analyze"]
        REG["registration.register()<br/>→ dict{edges:[start,end]}"]
        MAP["LayoutMapper.to_edge_dtos()<br/>→ final_e_dtos (3D)"]
        DOWN["facade: 3D→2D 하강<br/>(양끝이 같은 뷰에 투영된 edge만)"]
        AIE["ai_edges (2D 투영)"]
        FINE1["final_edges (3D 원본)"]
        REG --> MAP --> DOWN --> AIE
        MAP --> FINE1
    end

    subgraph EDIT["사용자 수정"]
        PATCH["PATCH .../correction"]
        CORR["corrected_edges (2D 수정)"]
        PATCH --> CORR
    end

    subgraph P2["Phase 2: reconstruct"]
        LIFT["lift_service<br/>corr2d→3d 매핑 · dedup · 미지 제거"]
        FINE2["final_edges (3D, 재작성)"]
        LIFT --> FINE2
    end

    CORR --> LIFT

    ROOM["Room 도메인 객체<br/>ai_edges / corrected_edges / final_edges"]
    AIE --> ROOM
    FINE1 --> ROOM
    CORR --> ROOM
    FINE2 --> ROOM

    BUILD["room_repository._build_edge_orms()<br/>3종 flatten + source 태그 부착"]
    ROOM --> BUILD

    subgraph ORM["EdgeORM 생성 (source별)"]
        O1["EdgeORM(source=AI)"]
        O2["EdgeORM(source=CORRECTED)"]
        O3["EdgeORM(source=FINAL)"]
    end
    BUILD --> O1 & O2 & O3

    DB[("DB: edges 테이블<br/>PK (id, source) — 3버전 공존<br/>source: ai | corrected | final<br/>room_id → rooms.id (CASCADE)<br/>(start/end_vertex_id, source)<br/>복합 FK → vertices")]
    O1 & O2 & O3 -->|"vertices → edges 순서<br/>(FK 제약 준수)"| DB

    WH{"webhook/payload.py"}
    DB --> WH
    WH -->|pending_correction| WH1["roomDataJson<br/>{aiVertices, aiEdges}"]
    WH -->|completed| WH2["roomDataJson<br/>{finalVertices, finalEdges}"]
```

---

## 핵심 저장 규칙

| 규칙 | 이유 |
|---|---|
| edge 는 좌표 없음 — `(start_vertex_id, end_vertex_id)` 참조만 | 좌표는 vertex 가 소유 |
| PK = `(id, source)` 복합키 | 같은 논리 edge 를 AI/CORRECTED/FINAL 3버전으로 공존 저장 |
| edge→vertex 도 **복합 FK** `(id, source)`, edge.source = 양끝 정점.source | vertex 가 복합 PK 라 단일 FK 로는 불일치 |

## 관련 코드

- `app/domain/models/edge.py` — Edge 도메인 모델
- `app/infrastructure/ai/mappers.py:LayoutMapper` — raw dict → EdgeDTO
- `app/application/facades/reconstruction_facade.py` — 3D→2D 하강(analyze), lift 호출(reconstruct)
- `app/domain/services/lift_service.py` — corrected_edges 전면 재구성
- `app/infrastructure/persistence/orm_models.py:EdgeORM` — 복합 PK/FK 스키마
- `app/infrastructure/persistence/room_repository.py:_build_edge_orms` — source 태그 저장
- `models/hawp_corner/wireframe.py:build_edges` — 단일뷰 edge 추론
- `models/hybrid_consensus/model.py:_build_edges` — 멀티뷰 3D edge 추론
- `app/infrastructure/webhook/payload.py` — 외부 통지 페이로드
```
