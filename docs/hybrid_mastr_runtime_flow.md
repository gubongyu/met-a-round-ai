# hybrid_mastr 실행 흐름 (서버 동작 순서)

> `REGISTRATION_STRATEGY=hybrid_mastr` 설정 기준. analyze(Phase 1) 요청이 들어와
> MASt3R sparse-GA 백본으로 3D 코너를 만들어 webhook 으로 통지하기까지의 실제 코드 순서.
> (`.env`: `REGISTRATION_STRATEGY=hybrid_mastr`, `LAYOUT_STRATEGY=tcmax`, `HYBRID_MATCH_PRUNE` 미설정→false)

---

## 0. 프로세스 기동 (import 시점)

| 순서 | 위치 | 동작 |
|---|---|---|
| 0-1 | `app/main.py:7` | 어떤 앱 import 보다 먼저 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 설정 (torch 최초 CUDA 할당 전 필수 — reserved 단편화 완화) |
| 0-2 | `app/core/dependencies.py:43-58` | `_build_registration_strategy()` 가 `settings.registration_strategy="hybrid_mastr"` 를 읽어 **`MastrHybridStrategy()` 를 단일 인스턴스로 생성**. `_depth_strategy`/`_layout_strategy`(tcmax) 도 인스턴스만 만든다(가중치 로드는 아직 안 함) |
| 0-3 | `app/main.py:47` | `create_app()` — CORS·예외핸들러·라우터(`/api/v1`, `/api/v1/health`) 등록 |

## 1. 서버 startup (lifespan)

`app/main.py:37-44`

1. `settings = get_settings()`
2. **`await _registration_strategy.load_model(settings.registration_checkpoint)`** 만 호출한다.
   - `MastrHybridStrategy.load_model` (`mastr_registration_impl.py:25`):
     - `MastrHybridModel(match_prune=settings.hybrid_match_prune=False)` 생성
     - `asyncio.to_thread(m.load, layout_checkpoint, seg_checkpoint)` — 부모 `HybridConsensusModel.load()` 가 **`SingleViewFinalModel` 을 로드**(HAWP `.pth` + Mask2Former seg 를 GPU 상주). MASt3R 가중치는 여기서 로드하지 않음(요청마다 subprocess).
3. **depth / layout(tcmax) 전략은 상주 로드하지 않는다** — 8GB 카드에서 3D 백본 peak 와 겹쳐 OOM 을 유발하기 때문. analyze 경로는 registration 전략만 탄다.

> 이 시점 GPU 상주: 단일뷰 검출용 seg(Mask2Former)+HAWP (~0.9GB). MASt3R/VGGT 는 아직 없음.

## 2. analyze 요청 접수 (동기, 즉시 202)

`POST /api/v1/rooms/analyze` — `endpoints.py:34-52`

1. `webhook_url = request.webhook_url or settings.webhook_url` (요청 body > `.env WEBHOOK_URL` 폴백)
2. **`await facade.accept_analysis(request)`** — status `ANALYZING` 껍데기 Room 을 **선저장**(DB 커밋). BE 가 `GET /rooms/{id}` 폴링 가능.
3. `background_tasks.add_task(run_analysis_background, request, webhook_url)`
4. **즉시 `202 AckResponse(status="ANALYZING")` 반환** — 요청 세션은 여기서 닫힌다.

## 3. 백그라운드 추론 잡

응답 반환 후 실행. `run_analysis_background` (`dependencies.py:104`)

1. **`async with AsyncSessionFactory() as session`** — 요청 세션은 이미 닫혔으므로 잡이 **자기 세션**을 새로 연다 (FastAPI ≥0.106 yield teardown 순서).
2. `AnalyzeAndNotify(_build_background_facade(session), _webhook_notifier).run(request, webhook_url)` (`notify_jobs.py:27`)
   - `try: resp = await facade.analyze(request)` → 성공 시 analysis payload
   - `except:` Room 을 `FAILED` 로 저장 + failure payload
   - `finally` 성격으로 **항상 `notifier.notify(webhook_url, payload)`** (예외를 밖으로 올리지 않음)

## 4. facade.analyze — 오케스트레이션

`reconstruction_facade.py:54`

1. `asyncio.gather` 로 `image_handler.load(path)` 병렬 → **RGB uint8 ndarray 리스트**
2. **`result = await self._registration.register(images, [], [])`** ← depth/layout 인자는 빈 리스트(MASt3R hybrid 는 원본 이미지만 씀)
3. `LayoutMapper.map(result)` → `final_v_dtos / final_e_dtos` (3D 코너/엣지)
4. **뷰별 2D 투영**: `result["views"]` 의 검출 투영점 → `ai_vertices`(z=0, `image_index`+`source_vertex_id`)
5. **증강 투영**: `result["meta"]["views"]` 의 카메라(intr/extr)로 검출 안 된 뷰에도 `final_v` 를 투영(공동가시 확대 → lift 융합 강화)
6. **3D edge 하강**: 양 끝점이 같은 뷰에 투영된 edge 만 `ai_edges` 로
7. Room 을 status `PENDING_CORRECTION` + `ai_*`/`final_*`/`recon_meta` 로 저장(update/save)

## 5. MastrHybridStrategy.register — 계측 + 오프로드

`mastr_registration_impl.py:39`

```
async with measure("MastrHybrid", image_count=N):   # latency/GPU JSON 1줄 로깅
    return await asyncio.to_thread(self._model.reconstruct, images)   # 이벤트루프 비차단
```

실패 시 `ModelInferenceError("MASt3R 하이브리드 정합 추론 실패")` → facade/핸들러 502 매핑(단, 백그라운드 잡이라 밖으로는 안 나가고 FAILED webhook).

## 6. MastrHybridModel.reconstruct — 핵심 파이프라인

부모 `HybridConsensusModel.reconstruct` (`hybrid_consensus/model.py:134`) 를 그대로 타되,
**3D 백본(_run_backbone)만 MASt3R 로 교체**된다.

| ① | **뷰별 단일뷰 검출** | 각 RGB → `SingleViewFinalModel._detect` → TC/BC 2D 검출 + 후보 풀(cand_pool). seg_map 도 여기서 확보. (MASt3R 전 — 단일뷰 스테이지는 in-process, 요청마다 DAV2/NormalBae/GeoCalib 로드→추론→해제, LINEA 는 subprocess) |
| ①.5 | **MASt3R match-prune** | `HYBRID_MATCH_PRUNE=false` 이므로 **건너뜀**. (true 였다면 `client.run_match_pairs` + `matching.run_verify/prune_dets` 로 대응 없는 확신 FP 제거) |
| ② | **3D 백본 = MASt3R GA** (`mastr_recon/model.py:39`) | `_offload_single_view()`(seg+HAWP → CPU) → **`client.run_ga(images)`** (subprocess `worker.py` 가 GPU 독점, `O(N²)` symmetrized pairs sparse-GA, peak ~2.9GB) → `_restore_single_view()` → **`adapter.ga_to_z(ga)`** (GA dict → VGGT-Z 계약 `world_points/conf/extr/intr`, 뷰별 grid 를 최소 공통 (H,W) 로 통일) |
| ③ | **바닥 RANSAC 평면** | seg 를 (W,H) 로 리사이즈 → FLOOR 점군 → `fit_plane_ransac` → `floor_plane=(n_f,d_f)` |
| ④ | **뷰별 depth map** | `world_points` 를 카메라 좌표로 변환한 z (가림 검사용) + `r3d`(3D 병합 반경 = 점군 대각 × `r3d_frac 0.12`) 계산 |
| ⑤ | **lift → cluster → assemble** | `lift_detections`(가려진 BC 는 ray∩바닥평면 해석해) → `consensus_cluster`(view-disjoint 3D 클러스터) → `assemble_hybrid`(원 검출 유지·확신 부정만 제거 `min_vis_miss`·후보 승격 transfer) |
| ⑥ | **계약 조립** | 채택 클러스터 median → 3D `vertices`, per-view 2D → `views`, `_build_edges`(TC↔BC 수직모서리 + 타입별 1D 아웃라인) → `edges`, 카메라/평면/v_up → `meta` |
| ⑥.5 | **`_augment_meta` (MASt3R 전용)** | `meta["metric"] = {scale_source:"mastr_ga_metric", unit:"meters", ...}`. 가능하면 `ceiling_height_m`(CEILING seg 평면 fit → 바닥법선 거리) 주입 ← **VGGT 경로엔 없는, hybrid_mastr 만의 산출물** |

반환: `{"vertices", "edges", "views", "meta"}` (registration 계약 dict). 좌표는 **GA 미터**.

## 7. webhook 통지 (백그라운드 잡 말미)

`notify_jobs.py:35` + `webhook/payload.py`

- **성공** → `build_analysis_payload` → status `WAITING_FOR_CORRECTION`, `roomDataJson = {"aiVertices","aiEdges"}` (이중 인코딩 문자열)
- **실패** → `build_failure_payload` → status `FAILED`, `roomDataJson=null` (Room 도 FAILED 저장)
- `HttpWebhookNotifier.notify` — 전송 실패 시 **3회 재시도 후 로그만** (BE 는 `GET /rooms/{id}` 폴링 복구)

---

## VGGT(hybrid_consensus) 대비 hybrid_mastr 의 차이 요약

| 단계 | hybrid_consensus | hybrid_mastr |
|---|---|---|
| 3D 백본 (②) | VGGT-1B 1 forward, in-process, 즉시 해제 | **MASt3R sparse-GA, subprocess 독점, `O(N²)` pairs** |
| 필요 가중치 | VGGT-1B(HF 자동) | **`checkpoints/mast3r_catmlpdpt_metric`** (HF 디렉토리), VGGT 불필요 |
| 좌표 단위 | 상대 스케일 | **미터** (`meta.metric`) |
| meta 확장(⑥.5) | 없음(no-op) | `metric` 블록 + `ceiling_height_m` |
| 코너 정확도 | real ALL 0.623 | **동률 0.623** (백본 무관성) |
| ①·③~⑦ 전부 | — | **동일** (부모 100% 재사용) |

## 주의 (Known Issues 관련)
- MASt3R 는 croco `models` 패키지가 서버 top-level `models` 와 충돌 → **반드시 subprocess `worker.py`** 로 격리 (in-process import 금지). croco 재-vendoring 시 `croco/models/__init__.py` shim 유지 필수.
- sparse-GA 는 **symmetrized complete pairs 필수** (worker 가 `make_pairs(symmetrize=True)` 보장).
- subprocess stderr 는 **UTF-8 강제 디코드**(`client._run_worker`) — WSL2 ASCII 로케일에서 한글 진단이 `UnicodeDecodeError` 로 결과를 가리는 것 방지.
- GA peak(~2.9GB)는 subprocess 소유라 in-process `torch.cuda.max_memory_allocated()` 에 안 잡힘.
- focal ~1.2× bias 로 절대값 ±20% (줄자 GT 대기) — 상대 구조·천장고는 신뢰 가능.
</content>
</invoke>
