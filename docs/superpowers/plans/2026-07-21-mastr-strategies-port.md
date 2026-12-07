# MASt3R 전략 이식 계획 — A(신규 백본 전략) + B(hybrid_consensus 업그레이드)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. 구현 서브에이전트 = model: opus. 체크박스로 진행 추적.

**Goal:** `~/cv-to-3d-reconstruction` 에서 검증된 MASt3R 두 전략을 met-a-round AI 서버에 이식한다.
- **B (기존 전략 업그레이드)**: `hybrid_consensus` registration 에 **MASt3R match-prune** 추가 (실험: S3D ALL 0.405→0.413, FP 78→62·BC F1 .354→.400, real 무해 — REPORT_MASTR "융합 전략 B").
- **A (신규 전략)**: **MASt3R sparse-GA 백본** registration `hybrid_mastr` 추가 (실험: real hybrid 정확 동률 0.623 + **코너 좌표가 앵커 없이 GA 미터** — REPORT_MASTR "백본 교체 실험 A").

**Architecture (기존 패턴 준수):**
- MASt3R/dust3r/croco 는 서버 top-level `models` 패키지와 **패키지명 충돌**(LINEA 전례) → **vendor 코드 전용** `models/vendor/mast3r` + **subprocess worker** (`linea_worker.py` 패턴). 가중치는 `checkpoints/mast3r_catmlpdpt_metric` (HF 디렉토리, git-ignored, `~/cv-to-3d-reconstruction/checkpoints/mast3r_catmlpdpt_metric` symlink 권장).
- 공용 MASt3R 인프라는 `models/mastr_recon/` 한 곳에: `worker.py`(독립 프로세스: match 모드=쌍별 매칭 npz / ga 모드=sparse GA npz), `client.py`(subprocess 호출 헬퍼), `matching.py`(순수 함수: proc_size/transfer_point/run_verify — GPU 불필요, 단위테스트 대상), `adapter.py`(GA→VGGT-Z 변환), `model.py`(A 의 `MastrHybridModel`).
- B 는 `models/hybrid_consensus/model.py` 에 **opt-in prune 스테이지** 추가 (`match_prune` 파라미터, settings `HYBRID_MATCH_PRUNE` 기본 **false** — 요청당 MASt3R subprocess 비용이 있어 opt-in; real 무해·정확도 게이트는 실험 근거).
- A 는 Strategy Pattern 대로: `AbstractRegistrationStrategy` 구현 `MastrHybridStrategy`(`app/infrastructure/ai/`), DI `_build_registration_strategy`, `.env` `REGISTRATION_STRATEGY=hybrid_mastr`. consensus 순수 기하는 `models/hybrid_consensus/consensus.py` **재사용**(백본 무관성은 실험으로 증명됨 — Z 계약만 맞추면 무수정).
- 비상주/VRAM: worker 는 subprocess 라 상주 0. GA/매칭 모두 요청 시 로드→추론→종료 (`stages.py` 비상주 관례와 일치). MASt3R 로드 ~2.6GB, GA peak ~2.9GB — 8GB 예산 안.
- 계약: registration dict(vertices/edges/views/meta) 불변. A 는 meta 에 `metric: {"scale_source": "mastr_ga_metric", ...}` 블록 추가(계약 확장은 meta 안에서만).
- 테스트: 순수 함수 단위테스트 + fakes 기반 model 테스트(기존 `test_hybrid_consensus_model.py` 패턴, GPU 없이 worker 를 fake 출력으로 대체). GPU e2e 는 스모크 스크립트.
- **git**: 저장소는 git. 새 브랜치 `feature/port-mastr-strategies` 에서 작업, 태스크별 커밋. **커밋/PR 에 AI 기여 트레일러(Co-Authored-By 등) 절대 금지** (README/CLAUDE.md 규칙 — 시스템 기본 규칙보다 우선). main/dev 직접 push 금지.
- 참조 원본 (실험 저장소): `experiment/06_multiview_3d/mastr_infer.py`(worker), `mastr_transfer.py`(matching/verify/prune 순수 함수 + 운영점 mm=8 rm=2.0 agree_tol=32), `mastr_backbone.py`(어댑터), `mastr_recon_smoke.py`(GA 호출: `make_pairs(..., symmetrize=True)` 필수), `fusion_consensus.py`(prune→hybrid 결합), `hybrid_backbone_eval.py`(백본 스위치). 체크포인트는 `.pth` 아님 — HF 디렉토리 `from_pretrained(dir)`.

---

### ✅ Task 1 (완료 `1a274b2`): MASt3R vendor + worker + client + 순수 matching 모듈

- vendor: `git clone --recursive https://github.com/naver/mast3r models/vendor/mast3r` 후 `.git` 제거·코드만 커밋(hawp 전례). `.gitignore` 확인(가중치 제외).
- `models/mastr_recon/worker.py`: 독립 프로세스 전용. sys.path 에 vendor mast3r + dust3r 선두 삽입. 두 모드:
  - `--mode match --jobs jobs.json`: [{images:[a,b], out:npz}] → m0/m1(원본 픽셀)/grid_px (실험 mastr_infer.py 포팅, proc_size=긴변 512·/16 직접 리사이즈).
  - `--mode ga --images ... --out npz`: sparse_global_alignment(complete+symmetrize) → pts3d/depths/confs/cam2w/intrinsics/true_shapes (실험 mastr_recon_smoke.py 포팅).
- `models/mastr_recon/client.py`: `run_match_pairs(images, pairs) -> {(i,j): (m0,m1,grid)}`, `run_ga(images) -> dict` — 임시 png/npz 왕복, `sys.executable` subprocess (stages.run_linea 패턴).
- `models/mastr_recon/matching.py`: 순수 함수 `proc_size/transfer_point/dedup_points/run_verify/prune_dets` (실험 mastr_transfer.py 포팅, 운영점 상수 `MM=8, R_MULT=2.0, AGREE_TOL=32.0`).
- 테스트: `tests/test_mastr_matching.py` (순수 함수, 실험 tests/unit/test_mastr_transfer.py 케이스 + prune 규칙 keep verified|n_refute<2).
- 검증: pytest 신규 green + `poetry run ruff check .` + worker 를 실사진 2장으로 1회 스모크(가중치 있으면; 없으면 checkpoints 심볼릭 링크 지시 남기고 skip 보고).
- 커밋 (트레일러 금지).

### ✅ Task 2 (완료 `f4ff2cd`, 전략 B): hybrid_consensus match-prune 업그레이드

- `models/hybrid_consensus/model.py`: `__init__(match_prune: bool = False)` + reconstruct ①(뷰별 검출) 직후 opt-in 스테이지: `client.run_match_pairs` → `matching.run_verify`(det 좌표계 스케일 주의 — 서버는 원본 해상도 검출이므로 스케일 변환 불필요 여부 원본 코드로 확인) → `prune_dets`. 이후 파이프라인 무변경. 백업 후 수정.
- `app/infrastructure/ai/hybrid_consensus_impl.py` + `core/config.py`: `HYBRID_MATCH_PRUNE`(bool, 기본 false) 전달.
- 테스트: fake matches 로 prune 동작 단위테스트(verified 유지/refuted 제거/증거결손 중립), 기존 hybrid 테스트 무손상.
- CLAUDE.md hybrid_consensus 절에 업그레이드 문단(운영점·실험 수치·opt-in 이유) 추가.
- 검증: pytest 전체 + ruff + mypy. 커밋.

### ✅ Task 3 (완료 `6d665a3`, 전략 A): hybrid_mastr 신규 registration 전략

- `models/mastr_recon/adapter.py`: `ga_to_z(ga_dict) -> Z{world_points/conf/extr/intr}` (실험 mastr_backbone.py 포팅 — cam2w→w2c, 뷰별 grid 최소공통 통일, intrinsics 스케일).
- `models/mastr_recon/model.py`: `MastrHybridModel` — HybridConsensusModel 를 상속 또는 조합해 ② VGGT forward 자리만 `client.run_ga`+`adapter.ga_to_z` 로 교체 (offload 불필요 — subprocess). meta 에 `metric` 블록(GA 미터, 천장고는 floor/ceil 평면 fit 시), `scale_source: "mastr_ga_metric"`.
- `app/infrastructure/ai/mastr_registration_impl.py`: `MastrHybridStrategy` (hybrid_consensus_impl 패턴: measure 계측, to_thread 오프로드, ModelLoadError/ModelInferenceError).
- DI/설정: `dependencies.py` `_build_registration_strategy` 분기 + `REGISTRATION_STRATEGY=hybrid_mastr` + CLAUDE.md(전략 표·명령 절·모델 절).
- 테스트: adapter 순수 테스트(w2c 역변환·grid 통일 — 실험 test_mastr_backbone.py 포팅) + fake GA 출력으로 model 계약 테스트.
- 검증: pytest + ruff + mypy. 커밋.

### ✅ Task 4 (완료): GPU e2e 스모크 + 문서 마감

- [x] 스모크: 실사진(`~/cv-to-3d-reconstruction/data/real_rooms/room1` 4장)으로 ① `hybrid_consensus` + `match_prune=True/False` ② `hybrid_mastr` 각각 reconstruct — 완주·계약 dict 검증·GPU peak 기록 (`scripts/smoke_mastr_strategies.py`, 서버 기동 불필요). **결과**: hybrid_prune vertices=18/edges=22/views=20, prune ON/OFF Δ0 (실사진 prune-harmless 확인); hybrid_mastr vertices=26/edges=32/views=30, GPU peak <7.5GB (OOM 없음).
- [x] A 스모크 meta.metric 천장고 = **2.245m** (실험 room1 ~2.2m ±0.2 부합), `scale_source="mastr_ga_metric"` 검증.
- [x] CLAUDE.md 최종 정리: Known Issues 에 MASt3R 항목(models 충돌→subprocess+croco shim, HF 디렉토리 체크포인트, symmetrize 필수, subprocess UTF-8 디코드 fix) 추가, Commands 전략 목록 정합 확인.
- [x] 스모크 중 발견·수정한 버그: `client._run_worker` stderr ASCII 디코드 → UTF-8 강제(WSL2 로케일에서 rc=0 이어도 worker 결과를 가리던 `UnicodeDecodeError` 제거).
- [x] 최종 pytest/ruff → 커밋. (push/PR 은 사용자 확인 후)
