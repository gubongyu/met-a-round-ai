# Met-A-round AI Server

같은 방을 여러 방향에서 찍은 **스마트폰 사진 4장**으로 방 구조(벽·바닥·천장 코너와 모서리)를 3D로 복원하는 AI 서버입니다.
깊이 센서 없이 RGB 사진만 쓰고, 공개 가중치 모델을 학습 없이 조합합니다.

- 한양대 컴퓨터소프트웨어학부 졸업 프로젝트 · 삼성생명 라이프놀로지랩 3기 (3인 팀: AI · 백엔드 · 프론트엔드)
- 이 레포는 팀에서 제가 맡은 **AI 파이프라인 + AI 서버(FastAPI)** 부분입니다. 팀 조직 레포의 2026-11 통합 시연 버전을 개인 레포로 옮겼고, 커밋 이력은 포함하지 않았습니다.
- 메인 백엔드(Kotlin · Spring Boot)와 앱 프론트엔드는 팀원 담당이라 이 레포에 없습니다.
- 시연 웹(사진 4장 → 코너 추정 → 3D → 가구 배치 · 햇빛 시뮬레이션): [met-a-round-web](https://github.com/gubongyu/met-a-round-web)

## 서비스 흐름

```
사진 4장 등록 ─▶ AI 분석 ─▶ 사용자가 사진 위에서 점 보정 ─▶ AI 재구성(3D 확정) ─▶ 가구 배치 · GLB 저장 ─▶ 매물에서 다시 열람
                (이 서버)                                    (이 서버)
```

방 상태: `ANALYZING → WAITING_FOR_CORRECTION → RECONSTRUCTING → SUCCESS / FAILED`

## 최종 파이프라인 — 평면도 우선 방식 (`da3_footprint`)

천장 코너는 잘 보이지만 **바닥 코너는 가구에 가려 사진에 아예 안 보이는 경우가 많습니다.**
코너를 하나씩 찾는 대신, 방 전체 평면도를 먼저 닫고 그 꼭짓점을 코너로 쓰는 방식으로 바꿨습니다.

```
사진 N장
 → Mask2Former 분할 (벽 · 천장 · 바닥 구분, 가구 점 제거)
 → DA3 멀티뷰 동시 추론 (전 사진을 한 번에 → 같은 벽이 두 줄로 어긋나지 않음)
 → GeoCalib 중력 방향으로 위에서 내려다보기
 → 사진별 벽선 (Manhattan-RANSAC) → 사진 간 벽선 병합
 → 직교 격자로 닫힌 평면도 (rectilinear polygon)
 → 바닥 · 천장 높이 (+ 선택: Depth Pro 미터 배율)
 → 평면도 꼭짓점 = 천장 코너(TC) / 바닥 코너(BC)
```

## API

모든 `/api/v1/**` 요청은 `AI_SERVICE_KEY` 를 설정하면 `X-AI-Service-Key` 헤더로 검증합니다 (비워 두면 인증 OFF).

| 메서드 | 경로 | 설명 |
|---|---|---|
| `POST` | `/api/v1/rooms/analyze` | 사진 경로를 받아 **202 즉시 접수** → 백그라운드에서 멀티뷰 3D 추론 → 3D 코너 + 사진별 2D 투영 점·선 저장 |
| `POST` | `/api/v1/rooms/analyze/replay` | 백엔드 Outbox 재전송용. 끝난 작업이면 현재 결과를 다시 통지 |
| `GET` | `/api/v1/rooms/{room_id}` | 방 상태 · 결과 조회 (webhook 실패 시 백엔드의 폴링 경로) |
| `PATCH` | `/api/v1/rooms/{room_id}/correction` | 사용자가 사진 위에서 옮기거나 지우거나 추가한 점 저장 |
| `POST` | `/api/v1/rooms/{room_id}/reconstruct` | **재추론 없이** 보정본을 3D로 올려 확정 (202 접수 → 백그라운드) |
| `GET` | `/api/health`, `/api/health/ready`, `/api/health/gpu`, `/api/health/checkpoints` | 상태 · 준비 여부 · GPU · 가중치 확인 |

### 비동기 처리

GPU 추론이 길어 요청을 붙잡고 있지 않도록 바꿨습니다 (2026-07 동기 → 비동기).

- `analyze` / `reconstruct` 는 **202 즉시 응답** 후 FastAPI `BackgroundTasks` 에서 추론합니다.
- 끝나면 백엔드 webhook 으로 결과를 POST 합니다. 전송 실패 시 3회 재시도, 그래도 실패하면 백엔드가 `GET /rooms/{id}` 폴링으로 복구합니다.
- 백그라운드 잡은 요청 세션이 닫힌 뒤 실행되므로 자체 DB 세션을 엽니다.
- 같은 `roomId` 재전송은 재추론 없이 현재 상태로 응답합니다 (백엔드 Outbox at-least-once 대응).

### 보정 후 3D 재계산 (`reconstruct`)

- 옮긴 점: 원래 카메라 깊이를 유지한 채 역투영
- 지운 점: 모든 사진에서 사라졌을 때만 제거
- 추가한 점: 다른 사진의 광선과 삼각측량 → 실패하면 벽면 → 천장·바닥 평면과의 교점
- 이후 직교축 스냅 · 바닥 평탄화 (천장은 높이 차 15% 이내일 때만)

## 모델 전략

추론 모델은 `.env` 로 바꿀 수 있습니다. 기본값 `mock` 은 GPU · 가중치 없이 돌아가서 CI 와 로컬 개발에 씁니다.

| `REGISTRATION_STRATEGY` | 내용 |
|---|---|
| `mock` (기본) | 결정적 가짜 결과 — GPU 불필요 |
| `da3_footprint` | **최종 제출 설정.** 위 평면도 우선 방식 |
| `vggt` | VGGT-1B 멀티뷰 3D + 평면 교점 |
| `hybrid_consensus` | 단일 사진 코너 검출 × VGGT 3D 합의 |
| `hybrid_mastr` | 위와 같고 3D 백본만 MASt3R |

`da3_footprint` 옵션:

- `DA3_CORNER_MIX=off` (기본, 제출 설정) — 평면도 꼭짓점만 사용. `kink` · `hawp` 는 천장 코너를 보강하지만 방에 따라 오히려 나빠져 기본에서 뺐습니다 (아래 결과 참고).
- `DA3_METRIC=true` — Depth Pro 로 상대 깊이를 미터 단위로 맞춥니다. 형태 · F1 은 그대로이고 좌표에 배율만 곱합니다.

## 결과

코너 평가 기준: 1280px 기준 40px 안, 1:1 매칭, 사진별 TP · FP · FN 합산 P/R/F1.

| 방 | 지표 | 값 |
|---|---|---|
| room6 (직육면체 회의실) | 천장 코너 F1 / 바닥 코너 F1 / 전체 F1 | 0.500 / 0.353 / 0.432 |
| room1 (꺾인 방, 참고) | 천장 코너 F1 / 바닥 코너 F1 | 0.579 / 0.357 |
| room4 (직사각형 방) | 평면도 F1 / 벽선 F1 | 1.000 / 0.889 |

- 바닥 코너: 천장 코너를 중력 방향으로 바닥 평면까지 내리는 방식으로 room1 바닥 코너 재현율 0.10 → 0.50.
- 평면도 F1 1.000 은 벽 개수 · 위치가 맞았다는 뜻이고 치수 정확도는 아닙니다. 미터 치수는 줄자 실측 비교 전입니다.
- 평가 데이터가 작습니다 (코너 정답 room1 31개, room6 21개). room1 은 개발용, room6 은 설정 선택에 썼으므로 독립 평가 방이 아닙니다.
- 개발 방(room1)에서 좋았던 천장 코너 보강이 새 방(room6)의 세로 패널 무늬를 천장 꺾임으로 오인해 최하위가 되어, 제출 설정을 보강 없음(`off`)으로 바꿨습니다.

## 실험 과정

검출 알고리즘은 별도 연구 레포에서 실험·평가하고, 검증된 방법만 이 서버에 옮겼습니다.
각 시도는 `문제·가설 → 실험 → 결과 → 다음 시도` 순서로 기록했고, 아래는 그 요약입니다.
수치는 직접 라벨링한 실사 정답(room1 코너 31개 · 벽선 41개 등)과 공개 데이터셋 Structured3D(S3D) 기준입니다.

### 단계별 요약

| 단계 | 시도 | 결과 | 다음으로 넘어간 이유 |
|---|---|---|---|
| 1. 고전 CV | depth 법선 + Shi-Tomasi 코너 → Mask2Former 분할 → 법선·depth·분할 경계 합성 | 가구 경계 노이즈가 분할로 정리되고 구조 선이 뚜렷해짐 | 선이 아니라 코너를 정량 평가해야 함 |
| 2. 코너 검출 + 평가 | 벽-천장 / 벽-바닥 코너 타입 분리, 수동 정답 + F1 평가 구축 | 실사 F1 0.342 → 0.433. **바닥 코너 재현율 0.10 고정** — 후처리 1,728개 조합을 다 돌려도 그대로 | 가려진 바닥 코너는 사진에 단서 자체가 없음 |
| 3. 카메라 기하 | 소실점으로 카메라 자세 · 초점거리 역산, metric depth 로 초점거리 보정 | 사진 한 장으로는 초점거리를 관측할 수 없음 (metric depth 로도 ~1.4배 편차) | 여러 장을 써야 함 |
| 4. 가림 공략 (단일 사진) | 3갈래 접합 코너, 가구를 지운 구조 이미지 | 정성적으로는 복원되지만 단일 사진이라 추정에 그침. 법선이 depth 크기보다 강한 신호임을 확인 | 멀티뷰 3D 로 전환 |
| 5. 멀티뷰 3D (VGGT) | VGGT 재구성 → 천장 코너를 바닥 평면으로 내리기 → 검출 × 3D 합의 | 각도 오차 −20° 이상 → −0.45°. S3D 바닥 코너 재현율 2배. S3D F1 최고 0.413 | 백본을 VGGT · MASt3R · DA3 로 바꿔도 실사 코너 F1 이 0.623 으로 **완전히 같음** — 백본은 병목이 아님 |
| 6. 단일 사진 최종 | GeoCalib 중력으로 바닥 코너 내리기, 천장 코너 검출 보강, CPU 버전 | **바닥 코너 재현율 0.10 → 0.50**, 천장 코너 F1 0.636, GPU 없이도 같은 0.623 | 단일 사진으로 3D 방을 만들면 벽이 납작해짐 |
| 7. 평면도 우선 (DA3) | 위에서 내려다본 평면도에서 벽선 추출 → 사진 간 병합 → 닫힌 평면도 → 미터 3D | 검출기 없이 코너 F1 0.561(검출 방식 최고 0.548 과 동급), 바닥 코너 재현율 0.600 | 최종 전략으로 서버 이식 (2026-08) |

### 결정에 영향을 준 실험

- **코너 → 방 전체로 문제 전환.** 마주 본 사진 쌍의 대응점이 5~22개뿐이라 코너 단위 매칭이 안 됐습니다. 코너 대신 방 평면도를 먼저 닫자 같은 벽이 하나로 모였습니다. 사진을 DA3 에 **한 번에** 넣었을 때 room1 평면도 F1 0.526 → 0.706.
- **벽선 추출 방법 비교.** Hough · IEPF · RDP · region-grow · LSD 는 과검출이나 실패, Manhattan-RANSAC 이 안정적이었습니다. 법선 투표 Hough(NHH)는 꺾인 방(room1)에, Manhattan-RANSAC 은 직사각형 방(room4)에 강했습니다 (NHH 0.741 / 0.800 vs Manhattan-RANSAC 0.435 / 0.889). room1 의 대각선이 실제 벽이 아니라 투영 왜곡이라는 가설로 Manhattan-RANSAC 을 기본으로 정했고, 3D 법선으로 직교 여부를 확인하는 검증은 남아 있습니다.
- **병합이 순이득으로 바뀐 지점.** 사진별 벽선을 겹치는 구간 기준으로 병합하자 벽선 F1 0.421 → 0.741 (room1), 0.833 → 0.909 (room4).
- **개발 방 최적화의 함정.** room1 에서 좋았던 천장 코너 보강(kink)이 새 방 room6 에서는 세로 패널 무늬를 천장 꺾임으로 오인해 F1 0.375 로 최하위였습니다 (보강 없음 0.500). 제출 설정을 보강 없음으로 바꾸고 서버 코드 그대로 다시 측정했습니다.
- **기각한 것.** 법선 노이즈 제거(코너 F1 변화 없음, 병목은 후보 생성), 점 정제(재현율 손해, 3회 재현), 입력 사진의 가구 마스킹(능선 14~30% 악화), Depth Pro 를 기하 융합에 쓰기(이득 없음 — 미터 배율 읽기에만 사용).

### 반복해서 확인된 교훈

1. 구조 신호로는 depth 크기보다 **법선**이 강하다.
2. 3D **백본은 코너 F1 의 병목이 아니다** — VGGT = MASt3R = DA3.
3. 재현율이 부족한 상황에서 점을 지우거나 정제하면 손해다.
4. 가려진 바닥 코너는 더 잘 찾는 게 아니라 **여러 사진 · 기하로 계산**해야 한다 (재현율 0.10 → 0.50 → 0.60).
5. 사진 한 장으로는 초점거리를 알 수 없다 — EXIF · GeoCalib · 멀티뷰가 필요하다.
6. **평가 인프라가 방향을 정한다.** 수동 정답이 없었다면 효과 없는 시도를 성공으로 착각했을 것이다.

## 8GB GPU 에서 돌리기

RTX 3060 Ti 8GB 에서 VGGT · hybrid 전략 5장 추론 시 메모리가 부족해 다음을 적용했습니다.

- VGGT aggregator bf16, 쓰지 않는 depth head 제거 → **VGGT 메모리 7.85 → 4.80 GB**
- 분할 · HAWP 모델은 CPU 로 오프로드, 모델을 상주시키지 않고 필요할 때 로드 · 해제
- DPT point head 프레임 단위 청킹, Depth Pro(~1.9GB) 지연 로드
- 패키지가 충돌하는 모델(LINEA · MASt3R)은 subprocess 로 분리 실행

## 구조 (DDD / Hexagonal)

```
app/
├── interfaces/      FastAPI 라우터 (rooms, health)
├── application/     Facade · 유스케이스 (analyze / correction / reconstruct / webhook 통지)
├── domain/          순수 도메인 — 모델, DTO, AI 포트(추상 전략), lift 등 도메인 서비스
├── infrastructure/  어댑터 — AI 전략 구현, SQLAlchemy, 이미지 입력(S3 · URL · HEIC), webhook
└── core/            설정, DI, 로깅(지연 · GPU 메모리 계측), 인증
models/              모델별 추론 코드 (da3_footprint, vggt_recon, mastr_recon, hawp_corner, ...)
models/vendor/       벤더링한 외부 코드 (HAWPv3, LINEA, MASt3R, Depth Anything V2)
tests/               pytest
docs/                설계 · 구현 기록
```

의존 방향은 `interfaces → application → domain ← infrastructure` 입니다. 새 모델은 `domain/strategies` 의 포트를 구현하고 정해진 `vertices / edges` dict 형식만 지키면 나머지 코드에 영향이 없습니다.

## 실행

필요: Python 3.12, Poetry, MySQL (GPU 전략을 쓸 때만 CUDA GPU)

```bash
poetry install
cp .env.example .env            # DB_URL 등 수정. 기본 전략은 mock
poetry run uvicorn app.main:app --reload
```

```bash
poetry run pytest               # 테스트 (mock 전략 — GPU 불필요)
poetry run ruff check .
poetry run mypy app
```

- `da3_footprint` 를 쓰려면 DA3 를 따로 설치합니다. 선언 의존성이 torch · numpy 고정 버전과 충돌해 `--no-deps` 로 넣습니다 (정확한 명령은 `pyproject.toml` 주석 참고).
  ```bash
  poetry run pip install depth-anything-3 --no-deps
  ```
- GPU 전략용 가중치는 `checkpoints/` 아래에 둡니다 (git 에 포함하지 않음). VGGT · Depth Pro · NormalBae 등은 첫 실행 때 Hugging Face 에서 내려받습니다.
- `app/infrastructure/redis/` 는 초기 구조에서 남은 코드로, 현재 요청 경로에서는 쓰지 않습니다 (비동기 처리는 `BackgroundTasks`).

## 기술 스택

Python 3.12 · FastAPI · Pydantic · SQLAlchemy(async) + aiomysql · PyTorch 2.4.1 (CUDA 12.4) · Poetry · pytest · ruff · mypy

모델: DA3 · Mask2Former (ADE20K) · GeoCalib · Depth Pro · Depth Anything V2 · VGGT · MASt3R · HAWPv3 · LINEA · NormalBae

## 외부 코드 라이선스

`models/vendor/` 의 코드는 각 원저작자의 라이선스를 따릅니다 (폴더 안 `LICENSE` 참고).
특히 **MASt3R 는 CC BY-NC-SA 4.0 (비상업)** 이므로 `hybrid_mastr` · `HYBRID_MATCH_PRUNE` 는 상업적으로 쓸 수 없습니다. 최종 설정 `da3_footprint` 는 MASt3R 를 쓰지 않습니다.
