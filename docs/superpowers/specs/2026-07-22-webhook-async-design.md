# Webhook 비동기 통지 설계 — analyze / reconstruct → Spring BE 콜백

날짜: 2026-07-22
상태: 사용자 승인 (구현 전)

## 목적

`POST /rooms/analyze` 와 `POST /rooms/{room_id}/reconstruct` 를 **비동기(202 + webhook)** 로 전환한다.
AI 서버는 요청을 즉시 접수(202)하고, 추론 완료/실패 시 Spring BE 의 webhook 엔드포인트로 결과를 POST 한다.

- 기본 webhook URL(폴백): `https://<backend-tunnel>/api/webhook`
  (호출 서버 주소 + `/api/webhook` — ngrok 주소는 바뀔 수 있으므로 `.env` 로 관리)

## 결정 사항 (사용자 확정)

1. **URL 소스**: 요청 optional `webhookUrl` 필드 + `.env` `WEBHOOK_URL` 폴백.
2. **실패 통지**: 추론 실패 시 `status: "FAILED"`, `roomDataJson: null` 로도 webhook 전송.
3. **호출 방식**: 완전 비동기 전환 — analyze/reconstruct 는 202 즉시 반환, 결과는 webhook 으로만 통지.
   (기존 동기 플로우는 의도적으로 깨짐 — BE 가 webhook 수신을 전제.)

## 아키텍처 (채택: FastAPI BackgroundTasks + httpx)

Redis `TaskQueue` 는 현재 미배선·소비 워커 부재이므로 사용하지 않는다. GPU 모델이 서버
프로세스에 상주하므로 추론도 같은 프로세스의 BackgroundTasks 로 실행한다. (대안이었던
별도 워커 프로세스는 8GB VRAM 이중 상주 문제로 기각.)

### 1. 스키마 / 설정 / 도메인

- `RoomRequest` (`app/domain/schemas/room_schemas.py`): `webhook_url: str | None = None`
  (CamelModel alias → `webhookUrl`) 추가.
- `Settings` (`app/core/config.py`): `webhook_url: str = "https://<backend-tunnel>/api/webhook"`
  (`.env` `WEBHOOK_URL` 로 오버라이드).
- `Room` 도메인 + `RoomORM`: `webhook_url: str | None` 필드/컬럼 추가 —
  analyze 때 확정된 URL 을 저장해 body 없는 reconstruct 가 재사용한다.
  URL 확정 우선순위: 요청 `webhookUrl` > `.env` `WEBHOOK_URL`.

### 2. Webhook 포트/어댑터 (hexagonal)

- 포트: `app/domain/strategies/` 가 아닌 **도메인 포트** `app/domain/webhook_interfaces.py`
  (repository_interfaces 패턴과 동일) — `AbstractWebhookNotifier.notify(url, payload) -> None`.
- 구현: `app/infrastructure/webhook/client.py` `HttpWebhookNotifier` —
  httpx `AsyncClient` POST, 실패 시 3회 재시도(지수 백오프 1s/2s/4s), 최종 실패는
  JSON 로그만 남기고 삼킨다(AI 서버 안정성 우선).
- DI: `app/core/dependencies.py` 에 싱글턴 조립.

### 3. 페이로드 계약 (Spring `AiWebhookRequest`)

```json
{
  "aiRoomId": "<BE가 analyze 때 넘긴 roomId UUID>",
  "status": "WAITING_FOR_CORRECTION | SUCCESS | FAILED",
  "roomDataJson": "<JSON 문자열 (이중 인코딩, camelCase)> | null",
  "modelUrl": null,
  "fileSizeMb": null,
  "format": null
}
```

- analyze 완료: `status=WAITING_FOR_CORRECTION`,
  `roomDataJson = json.dumps({"aiVertices":[...],"aiEdges":[...]})` — RoomResponse 의
  `ai_vertices/ai_edges` 를 camelCase 로 직렬화(VertexDTO 의 imageIndex/sourceVertexId 포함).
- reconstruct 완료: `status=SUCCESS`,
  `roomDataJson = json.dumps({"finalVertices":[...],"finalEdges":[...]})`.
- 실패(양쪽 공통): `status=FAILED`, `roomDataJson=null`.
- 상태 매핑 단일 출처: `RoomStatus.PENDING_CORRECTION → "WAITING_FOR_CORRECTION"`,
  `RoomStatus.COMPLETED → "SUCCESS"`, 예외 → `"FAILED"` (webhook 모듈 내 매핑 함수).

### 4. 엔드포인트 / 플로우 변경

- `POST /rooms/analyze` → **202** 즉시 반환, body `{"roomId": <uuid>, "status": "ANALYZING"}`.
  접수 시 Room 을 `status=ANALYZING`, `webhook_url` 포함으로 **선저장**한 뒤 BackgroundTasks 로:
  추론 → Room 갱신(`pending_correction`) → webhook(WAITING_FOR_CORRECTION).
  예외 시 Room `status=FAILED` 저장 + webhook(FAILED).
- `POST /rooms/{room_id}/reconstruct` → **202**, body `{"roomId": <uuid>, "status": "RECONSTRUCTING"}`.
  Room 부재 시 기존대로 404 동기 반환(접수 전 검증). BackgroundTasks 로: lift →
  `completed` → webhook(SUCCESS); 예외 시 `FAILED` 저장 + webhook(FAILED).
- `GET /rooms/{id}`, `PATCH correction` 은 동기 유지.
- Facade 는 분석/재구성 본체를 유지하되, 엔드포인트가 202 ack 후 백그라운드에서
  facade 메서드 + webhook 통지를 실행하는 오케스트레이션 함수를 application 층에 둔다
  (`use_cases` 또는 facade 메서드 — 구현 계획에서 확정).

### 5. 에러 처리

- 추론 예외(`ModelInferenceError` 포함 모든 예외): Room `FAILED` 저장 + FAILED webhook.
  백그라운드이므로 HTTP 502 매핑은 더 이상 해당 없음.
- webhook 전송 실패: 재시도 후 로그. Room 상태는 추론 결과 기준으로 이미 저장돼 있어
  BE 는 `GET /rooms/{id}` 폴링으로 복구 가능.

### 6. 테스트

- 단위: 페이로드 빌더(상태 매핑, camelCase 이중 인코딩, null 처리), notifier 재시도.
- 통합: mock registration 전략으로 analyze 202 → webhook mock(httpx MockTransport 또는
  respx)에 WAITING_FOR_CORRECTION 페이로드 도착 검증; reconstruct SUCCESS 동일;
  강제 예외 시 FAILED 검증.

## 비고

- httpx 는 이미 의존성에 있음(`^0.27.0`). `RoomStatus` 에 ANALYZING/RECONSTRUCTING/FAILED
  기존 존재 — enum 변경 불요.
- DB 는 `webhook_url` 컬럼 1개 추가(nullable). 코드베이스에 `create_all`/마이그레이션 도구가
  없어 테이블 DDL 은 외부 관리로 보임 — 기존 DB 에는
  `ALTER TABLE rooms ADD COLUMN webhook_url VARCHAR(512) NULL` 수동 적용 필요(구현 시 안내).
