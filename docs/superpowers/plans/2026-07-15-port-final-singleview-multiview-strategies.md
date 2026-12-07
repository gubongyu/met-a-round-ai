# 단일뷰·멀티뷰 최종 전략 이식 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) 문법으로 추적한다.

**Goal:** 실험 저장소(`~/cv-to-3d-reconstruction`)의 검증된 최고 성능 전략 2개 — 단일뷰 최종(tc_boost+room_structure, real F1 0.623)과 멀티뷰 hybrid_consensus(S3D F1 0.405) — 를 AI 서버에 `FinalSingleViewStrategy`(layout 포트) / `HybridConsensusStrategy`(registration 포트)로 이식한다.

**Architecture:** 서버의 기존 Strategy 패턴을 따른다. 순수 추론 코드는 `models/single_view_final/`, `models/hybrid_consensus/` 패키지로, 포트 구현(어댑터)은 `app/infrastructure/ai/`에 둔다. 단일뷰 모델은 `HawpCornerModel`을 상속해 seg/HAWP 로드를 재사용하고(tcmax 패턴), depth(DAV2)·LINEA(subprocess)·NormalBae·GeoCalib를 스테이지별 로드/해제로 추가한다(8GB VRAM). 멀티뷰 모델은 뷰별 단일뷰 검출 + `models/vggt_recon.runner.run_vggt` 재사용 + 3D 합의 병합으로 registration 계약 dict(vertices/edges/views/meta)를 만든다.

**Tech Stack:** Python 3.12, Poetry, PyTorch 2.4.1+cu124(핀 고정 — Known Issue), GeoCalib(git), controlnet-aux(NormalBae), LINEA(벤더링+subprocess), Depth-Anything-V2 vitl(벤더링), 기존 HAWP/Mask2Former/VGGT.

---

## 0. 필수 배경 (모든 작업자 공통)

### 참고 소스 (실험 저장소, 읽기 전용)

| 소스 | 내용 |
|---|---|
| `~/cv-to-3d-reconstruction/experiment/09_room_structure/tc_boost.py` | TC 5소스 융합: `build_tc_candidates`, `fuse_tc`, `ring_check`, `_cluster_normals`, `stage_normal`/`load_normal`, `stage_linea`/`load_linea` |
| `~/cv-to-3d-reconstruction/experiment/09_room_structure/room_structure.py` | BC: `gravity_dir2d`, `fit_floor_disparity_plane`, `gravity_drop_bc`, `add_gravity_bc`, `fuse_type`, `build_walls`, `build_all_candidates`, `HAWP_OP` |
| `~/cv-to-3d-reconstruction/experiment/09_room_structure/linea_infer.py` | LINEA subprocess 추론 (전체 90줄 — 거의 그대로 이식) |
| `~/cv-to-3d-reconstruction/experiment/06_multiview_3d/hybrid_consensus.py` | 멀티뷰: `_ray`, `_ray_plane`, `lift_detections`, `consensus_cluster`, `cluster_visibility`, `assemble_hybrid`, `detect_view`, `TC_CFG`, `BC_SOURCES` |
| `~/cv-to-3d-reconstruction/experiment/best_work/tc_max.py` | `walledge_ceiling_corners` (소스 D 기하) |
| `~/cv-to-3d-reconstruction/experiment/best_work/eval_junction_detector.py` | `has_vertical_support`(L371), `classify_junctions`의 `require_vert_for_bc` 게이트(L261) |
| `~/cv-to-3d-reconstruction/experiment/best_work/eval_normal_based.py` | `setup_normal_model`(L76), `infer_normal`(L81) — controlnet_aux NormalBae |
| `~/cv-to-3d-reconstruction/models/LINEA/` | LINEA 코드 (3.1MB, 벤더링 대상) |
| `~/cv-to-3d-reconstruction/models/Depth-Anything-V2/` | DAV2 코드 (벤더링 대상 — `depth_anything_v2/` 패키지만) |

### 최종 운영점 (hybrid_consensus.py L59-65 — 이 값이 표의 F1 0.623/0.405 를 낸 설정)

```python
# TC (fuse_tc 인자): sources, vote, ring_mode, snap  — horizon_mode=None, v_bonus=False
TC_CFG = {
    "real": (("A", "C", "D", "L", "E"), 0.60, "psoft", None),
    "s3d":  (("A", "C", "D", "L", "E"), 0.90, "psoft", 24),
}
BC_SOURCES = ("A", "G")   # fuse_type, vote 0.30
# HAWP 운영점 (room_structure.HAWP_OP["real"]):
#   junc_score=0.3, wall_proximity=3, wc_dilate=18, wf_dilate=25, vert_bc=True,
#   line_thresh=0.3, scales=(512,768,1024), hflip=True
# 융합 상수 (tc_boost.py L69-75): SRC_WEIGHT={"A":1.0,"C":0.7,"D":0.6,"L":0.6,"E":0.8},
#   V_BONUS=0.25, K_BONUS=0.25, RING_RADII=(10,16,24), RING_NSAMP=48,
#   RING_TOL_DEG=45.0, RING_MIN_FRAC=0.5, FUSE_RADIUS=22(radius 인자 기본)
# BC용 SRC_WEIGHT (room_structure.py L94): {"A":1.0,"C":0.7,"N":0.65,"G":0.55}
```

서버 기본값은 **real 운영점** (실사진 서비스). 파라미터는 모델 생성자 인자로 노출한다.

### 이식 시 공통 어댑테이션 규칙 (위반 = 버그)

1. **RGB/BGR**: 실험 코드는 `cv2.imread` BGR, 서버 `ImageHandler.load()`는 **RGB uint8**을 준다.
   - NormalBae `infer_normal(rgb_bgr, ...)`: 내부에서 `cv2.cvtColor(..., COLOR_BGR2RGB)` 수행 → 서버 포트는 **RGB를 그대로 PIL로** 넘기고 변환 코드를 제거한다.
   - GeoCalib stage(`room_structure.stage_geocalib` L363): `COLOR_BGR2RGB` 변환 → 서버 포트에서는 변환 제거(입력이 이미 RGB).
   - DAV2 `infer_image()`는 **BGR 입력을 가정**(내부에서 BGR2RGB) → 서버 포트는 호출 직전 `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`.
   - seg/기하 함수(label map, 좌표 연산)는 색상 무관 — 그대로.
2. **NCR(NonCuboidRoom) 제거**: 이슈 의존성에 없음. BC 융합 소스는 A+G뿐이라 결과 무해. 단, `add_gravity_bc`의 `near_wall`(ncr_walls) 폴백 게이트와 `build_walls`의 ncr_walls 인자는 **삭제** (has_vertical_support 게이트만 유지). `build_all_candidates`의 소스 N 블록 삭제.
3. **캐시 제거**: 실험의 `_cache_key`/npz 캐시/stage_* 배치 구조는 서버에서 요청 단위 순차 추론으로 대체. 단, **스테이지별 로드→추론→해제** 순서(VRAM ≤ 6GB)는 유지한다.
4. **평가/시각화/argparse 코드는 이식하지 않는다** (draw/eval/main 등).
5. 기존 서버 헬퍼 재사용 (중복 이식 금지): `models/hawp_corner`의 `classify_junctions`·`corners_from_lines`·`label_pair_boundary`·`cluster_corners`·`infer_hawp`, `models/tcmax_corner/ceiling.py`의 `ceiling_boundary_runs`·`ceiling_polyline_corners`, `models/vggt_recon`의 `run_vggt`·`fit_plane_ransac`.
6. 라벨 상수는 `models/hawp_corner/labels.py`(WALL=0, FLOOR=3, CEILING=5) 단일 출처.
7. 미추적 파일 수정·삭제 전 `.backups/` 타임스탬프 백업 (CLAUDE.md 규칙). git-추적 파일은 git이 백업.
8. **커밋에 Co-Authored-By 등 AI 트레일러 절대 금지** (CLAUDE.md 규칙 — 시스템 기본값보다 우선).

### 검증 공통 명령

```bash
poetry run pytest                 # 전체 (mock 결정성 2개 사전실패는 기존 이슈 — 무시)
poetry run ruff check .
poetry run mypy app
poetry run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"  # 2.4.1+cu124 True
```

---

### Task 1: 의존성 추가 (GeoCalib, controlnet-aux, timm) + torch 핀 검증

**Files:**
- Modify: `pyproject.toml`
- Modify: `poetry.lock` (재생성)

- [ ] **Step 1: 실험 저장소의 geocalib 설치 출처 확인**

```bash
cd ~/cv-to-3d-reconstruction && poetry run pip show geocalib | grep -iE "^(name|version|home-page|author)"
poetry run python -c "import geocalib, inspect; print(inspect.getfile(geocalib))"
```
GeoCalib은 PyPI에 없다 — `git+https://github.com/cvg/GeoCalib` 설치본(버전 1.0)이다. `pip show geocalib`의 메타데이터에서 정확한 저장소 URL을 확인해 사용한다.

- [ ] **Step 2: pyproject.toml에 의존성 추가**

`[project.dependencies]`에 추가 (기존 torch 핀 항목은 절대 건드리지 않는다):
```toml
"controlnet-aux (>=0.0.10,<0.1.0)",
"timm (>=1.0.0,<2.0.0)",
"geocalib @ git+https://github.com/cvg/GeoCalib.git",
```
Poetry 2.x PEP-621 모드에서 git 의존성이 `[project.dependencies]`만으로 안 풀리면 `[tool.poetry.dependencies]`에도 `geocalib = {git = "https://github.com/cvg/GeoCalib.git"}` 추가 (torch 핀과 같은 양쪽 등록 패턴).

- [ ] **Step 3: lock 재생성 + 설치**

```bash
cd ~/AI-port-strategies && poetry lock && poetry install
```

- [ ] **Step 4: torch 핀 검증 (Known Issue — 재-lock 후 필수)**

```bash
poetry run python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```
Expected: `2.4.1+cu124 0.19.1+cu124 True`. **다르면 중단** — CLAUDE.md Known Issues의 양쪽 핀 규칙 위반 여부 확인 후 수정.

- [ ] **Step 5: 신규 패키지 import 스모크**

```bash
poetry run python -c "from geocalib import GeoCalib; from controlnet_aux import NormalBaeDetector; import timm; print('ok')"
```
Expected: `ok`

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml poetry.lock
git commit -m "[chore] 단일뷰 최종 전략 의존성 추가 — GeoCalib·controlnet-aux·timm"
```

---

### Task 2: 벤더링 + 가중치 준비 (LINEA, Depth-Anything-V2)

**Files:**
- Create: `models/vendor/linea/` (실험 `models/LINEA/`에서 코드만 복사, ~3MB)
- Create: `models/vendor/depth_anything_v2/` (실험 `models/Depth-Anything-V2/depth_anything_v2/` 패키지만)
- Create: `checkpoints/` (symlink 배치, git-ignored)
- Modify: `.gitignore` (필요 시 — `checkpoints/`는 이미 무시 목록)

- [ ] **Step 1: LINEA 코드 벤더링**

```bash
mkdir -p models/vendor
cp -r ~/cv-to-3d-reconstruction/models/LINEA models/vendor/linea
find models/vendor/linea -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
find models/vendor/linea -name "*.ipynb" -delete
```
**주의**: LINEA는 top-level `models` 패키지명을 내부에서 쓴다(`from models.registry import ...`) — 서버의 `models/` 패키지와 충돌하므로 **같은 프로세스에서 import 금지**. Task 6의 subprocess worker만 이 경로를 sys.path에 넣는다. `models/vendor/linea/`에 `__init__.py`를 만들지 않는다(서버 패키지로 노출 안 함).

- [ ] **Step 2: DAV2 코드 벤더링**

```bash
cp -r ~/cv-to-3d-reconstruction/models/Depth-Anything-V2/depth_anything_v2 models/vendor/depth_anything_v2
find models/vendor/depth_anything_v2 -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
```
DAV2는 패키지명 충돌이 없으므로 `models/vendor/hawp`처럼 sys.path 등록으로 in-process import 한다.

- [ ] **Step 3: 가중치 symlink**

```bash
mkdir -p checkpoints
ln -sfn ~/cv-to-3d-reconstruction/checkpoints/linea_hgnetv2_l.pth checkpoints/linea_hgnetv2_l.pth
ln -sfn ~/cv-to-3d-reconstruction/checkpoints/depth_anything_v2_vitl.pth checkpoints/depth_anything_v2_vitl.pth
ln -sfn ~/cv-to-3d-reconstruction/checkpoints/hawpv3-imagenet-03a84.pth checkpoints/hawpv3-imagenet-03a84.pth
ln -sfn ~/cv-to-3d-reconstruction/models/mask2former checkpoints/mask2former
ls -la checkpoints/
```
GeoCalib 가중치는 torch hub 캐시(`~/.cache/torch/hub/geocalib/pinhole.tar`)에 이미 있음 — 자동 로드. NormalBae는 HF `lllyasviel/Annotators` 자동 로드.

- [ ] **Step 4: git 상태 확인 — 가중치가 추적되지 않는지**

```bash
git status --porcelain | grep -v "^??" ; git check-ignore checkpoints/linea_hgnetv2_l.pth && echo IGNORED
```
Expected: `IGNORED`. 벤더 코드(`models/vendor/linea`, `models/vendor/depth_anything_v2`)는 **추적 대상**(코드만, HAWP 벤더와 동일 정책).

- [ ] **Step 5: 벤더 스모크 (LINEA는 subprocess로만 — 여기선 DAV2만)**

```bash
poetry run python -c "
import sys; sys.path.insert(0, 'models/vendor')
from depth_anything_v2.dpt import DepthAnythingV2
print('dav2 ok')"
```
Expected: `dav2 ok`

- [ ] **Step 6: Commit**

```bash
git add models/vendor/linea models/vendor/depth_anything_v2
git commit -m "[feature] LINEA·Depth-Anything-V2 코드 벤더링 (가중치 제외)"
```

---

### Task 3: hawp_corner 확장 — `has_vertical_support` + BC 수직지지 게이트

단일뷰 최종 BC(소스 A)는 `vert_bc=True`(real) — junction을 BC로 인정하려면 긴 near-vertical 선 증거가 필요하다. 서버 `classify_junctions`에는 이 게이트가 없다.

**Files:**
- Modify: `models/hawp_corner/geometry.py` (`has_vertical_support` 추가 — 순수 기하)
- Modify: `models/hawp_corner/corners.py` (`classify_junctions`에 `lines/lscore/require_vert_for_bc` 인자)
- Modify: `models/hawp_corner/__init__.py` (재노출)
- Test: `tests/test_hawp_corner.py` (기존 파일에 테스트 추가)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_hawp_corner.py`에 추가:
```python
import numpy as np
from models.hawp_corner import has_vertical_support


class TestHasVerticalSupport:
    def test_long_vertical_line_near_point(self):
        lines = np.array([[100.0, 50.0, 102.0, 300.0]])  # 길이 250, 거의 수직
        lscore = np.array([0.9])
        assert has_vertical_support((101, 200), lines, lscore) is True

    def test_short_vertical_line_rejected(self):
        lines = np.array([[100.0, 50.0, 100.0, 120.0]])  # 길이 70 < min_len 120
        lscore = np.array([0.9])
        assert has_vertical_support((100, 80), lines, lscore) is False

    def test_horizontal_line_rejected(self):
        lines = np.array([[50.0, 100.0, 400.0, 105.0]])
        lscore = np.array([0.9])
        assert has_vertical_support((200, 100), lines, lscore) is False

    def test_far_line_rejected(self):
        lines = np.array([[100.0, 50.0, 102.0, 300.0]])
        lscore = np.array([0.9])
        assert has_vertical_support((300, 200), lines, lscore) is False

    def test_empty_lines(self):
        assert has_vertical_support((10, 10), np.zeros((0, 4)), np.zeros(0)) is False
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_hawp_corner.py -k VerticalSupport -v
```
Expected: FAIL (`ImportError: cannot import name 'has_vertical_support'`)

- [ ] **Step 3: 구현**

`~/cv-to-3d-reconstruction/experiment/best_work/eval_junction_detector.py` L371-387의 `has_vertical_support`를 `models/hawp_corner/geometry.py`로 이식. 내부의 `_seg_angle_deg`/`_seg_len`/`_point_seg_dist`는 서버 geometry.py에 이미 있는 `seg_angle_deg`/`near_segment` 계열과 대조해 **기존 함수 재사용**(없으면 함께 이식). 시그니처 유지:
```python
def has_vertical_support(pt, lines, lscore, line_thresh=0.3, vert_deg=55.0,
                         dist=18.0, min_len=120.0) -> bool:
```
`classify_junctions`(corners.py)에 하위호환 인자 추가 — 기본값이면 기존 동작과 동일:
```python
def classify_junctions(juncs, jscore, seg_map, wc_bound, wf_bound,
                       score_thresh=0.5, wc_dilate=25, wf_dilate=25,
                       wall_proximity=3, y_tc_hi=0.55, y_bc_lo=0.35,
                       lines=None, lscore=None, require_vert_for_bc=False) -> list[dict]:
```
BC 판정 분기(`ctype = "wall-floor"`) 직후에:
```python
        if ctype == "wall-floor" and require_vert_for_bc:
            if not has_vertical_support((px, py), lines, lscore,
                                        line_thresh=0.25, vert_deg=55.0,
                                        dist=24.0, min_len=80.0):
                continue
```
(임계 0.25/55/24/80은 실험 `add_gravity_bc`·`fuse_tc`에서 쓰인 검증 값 — eval_junction_detector L271-273의 기본값이 아니라 **호출부 값**을 따른다. 실험 `classify_junctions` 호출부인 room_structure.py L444-450을 교차 확인해 동일 임계를 쓸 것.)
`__init__.py`에 `has_vertical_support` 재노출 추가.

- [ ] **Step 4: 통과 확인 + 기존 테스트 회귀 없음**

```bash
poetry run pytest tests/test_hawp_corner.py tests/test_tcmax_corner.py -v
```
Expected: 신규 5개 PASS, 기존 전부 PASS.

- [ ] **Step 5: Commit**

```bash
git add models/hawp_corner tests/test_hawp_corner.py
git commit -m "[feature] hawp_corner 에 수직지지 게이트 추가 — BC vert_bc 운영점 지원"
```

---

### Task 4: `models/single_view_final` 순수 기하 — gravity.py + fusion.py

**Files:**
- Create: `models/single_view_final/__init__.py`
- Create: `models/single_view_final/gravity.py`
- Create: `models/single_view_final/fusion.py`
- Test: `tests/test_single_view_final_geometry.py`

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_single_view_final_geometry.py`)

```python
import numpy as np
import pytest

from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.single_view_final.gravity import (
    fit_floor_disparity_plane, gravity_dir2d, gravity_drop_bc,
)
from models.single_view_final.fusion import fuse_tc, fuse_type, ring_check


def _synthetic_scene(h=240, w=320, floor_y=180):
    """위=천장, 가운데=벽, 아래=바닥. disparity 는 아래로 갈수록 커지는 선형."""
    seg = np.full((h, w), WALL, np.int64)
    seg[:60] = CEILING
    seg[floor_y:] = FLOOR
    depth = np.tile(np.linspace(0.2, 1.0, h)[:, None], (1, w)).astype(np.float32)
    K = np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]], np.float32)
    g = np.array([0.0, 1.0, 0.0], np.float32)  # 중력 = 이미지 아래 방향
    return seg, depth, K, g


class TestGravity:
    def test_gravity_dir2d_points_down(self):
        _, _, K, g = _synthetic_scene()
        d = gravity_dir2d((160, 120), K, g)
        assert d[1] > 0.9  # 거의 순수 아래 방향

    def test_floor_plane_fits_linear_disparity(self):
        seg, depth, _, _ = _synthetic_scene()
        coef = fit_floor_disparity_plane(depth, seg)
        assert coef is not None
        a, b, c = coef
        # disparity 는 y 에만 선형: a≈0, b>0
        assert abs(a) < 1e-3 and b > 0

    def test_gravity_drop_bc_lands_near_floor_boundary(self):
        seg, depth, K, g = _synthetic_scene(floor_y=180)
        # 바닥 경계(y=180)가 가구로 가려진 상황 재현: 경계 위 벽 구간은 관측됨
        plane = fit_floor_disparity_plane(depth, seg)
        r = gravity_drop_bc((160, 62), K, g, depth, seg, plane)
        assert r is not None
        (bx, by), _ = r
        assert abs(bx - 160) <= 3
        assert abs(by - 180) <= 12  # 외삽 오차 허용

    def test_gravity_drop_bc_none_without_plane(self):
        seg, depth, K, g = _synthetic_scene()
        assert gravity_drop_bc((160, 62), K, g, depth, seg, None) is None


class TestFuseType:
    def test_two_sources_pass_vote(self):
        cands = [
            {"pt": (100, 50), "type": "wall-ceiling", "source": "A", "conf": 0.8},
            {"pt": (105, 52), "type": "wall-ceiling", "source": "G", "conf": 0.6},
        ]
        out = fuse_type(cands, {"A", "G"}, vote_thresh=0.30)
        assert len(out) == 1
        assert out[0]["sources"] == "AG"

    def test_low_conf_single_source_filtered(self):
        cands = [{"pt": (100, 50), "type": "wall-floor", "source": "G", "conf": 0.3}]
        # G weight 0.55 * 0.3 = 0.165 < 0.30
        assert fuse_type(cands, {"G"}, vote_thresh=0.30) == []

    def test_inferred_flag_when_no_visual_source(self):
        cands = [{"pt": (100, 50), "type": "wall-floor", "source": "G", "conf": 1.0}]
        out = fuse_type(cands, {"G"}, vote_thresh=0.30)
        assert out[0]["inferred"] is True


class TestRingCheck:
    def test_three_plane_corner_passes(self):
        h, w = 100, 100
        struct = np.ones((h, w), bool)
        nrm = np.zeros((h, w, 3), np.float32)
        # 3개 상이한 법선 영역이 (50,50) 주위에서 만남
        nrm[:50, :50] = [1, 0, 0]
        nrm[:50, 50:] = [0, 1, 0]
        nrm[50:, :] = [0, 0, 1]
        planes, frac, cov = ring_check((50, 50), nrm, struct)
        assert planes >= 3 and frac == pytest.approx(1.0)

    def test_two_plane_edge_fails(self):
        h, w = 100, 100
        struct = np.ones((h, w), bool)
        nrm = np.zeros((h, w, 3), np.float32)
        nrm[:, :50] = [1, 0, 0]
        nrm[:, 50:] = [0, 1, 0]
        planes, _, _ = ring_check((50, 50), nrm, struct)
        assert planes == 2


class TestFuseTc:
    def _ctx(self):
        h, w = 100, 100
        nrm = np.zeros((h, w, 3), np.float32)
        nrm[:50, :50] = [1, 0, 0]; nrm[:50, 50:] = [0, 1, 0]; nrm[50:, :] = [0, 0, 1]
        return {"lines": np.zeros((0, 4)), "lscore": np.zeros(0),
                "nrm": nrm, "struct_mask": np.ones((h, w), bool)}

    def test_psoft_bonus_pushes_over_vote(self):
        # A(1.0)*0.5 = 0.5 < 0.60, psoft 3면 +0.25 → 0.75 통과
        cands = [{"pt": (50, 50), "source": "A", "conf": 0.5}]
        out = fuse_tc(cands, self._ctx(), {"A"}, vote=0.60, ring_mode="psoft")
        assert len(out) == 1

    def test_below_vote_filtered(self):
        cands = [{"pt": (20, 80), "source": "C", "conf": 0.4}]  # C 0.7*0.4=0.28
        out = fuse_tc(cands, self._ctx(), {"C"}, vote=0.60, ring_mode=None)
        assert out == []

    def test_snap_relocates_dl_candidates(self):
        cands = [
            {"pt": (50, 50), "source": "C", "conf": 0.9},
            {"pt": (60, 55), "source": "D", "conf": 0.9,
             "snap_pt": (50, 50), "snap_d": 11.2},
        ]
        out = fuse_tc(cands, self._ctx(), {"C", "D"}, vote=0.60,
                      ring_mode=None, snap=24)
        assert len(out) == 1
        assert out[0]["pt"] == (50, 50)
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_single_view_final_geometry.py -v
```
Expected: FAIL (ModuleNotFoundError)

- [ ] **Step 3: 구현**

`models/single_view_final/gravity.py` — room_structure.py에서 이식 (전부 순수 numpy):
- `gravity_dir2d` (L199-210) 그대로.
- `fit_floor_disparity_plane` (L213-231) 그대로.
- `gravity_drop_bc` (L234-276) 그대로 (docstring 포함).
- 상단에 `from models.hawp_corner.labels import CEILING, FLOOR, WALL` (실험은 room_corner_detector에서 import).

`models/single_view_final/fusion.py` — tc_boost.py + room_structure.py에서 이식:
- 모듈 상수: `TC = "wall-ceiling"`, `BC = "wall-floor"`, `TC_SRC_WEIGHT = {"A":1.0,"C":0.7,"D":0.6,"L":0.6,"E":0.8}`, `BC_SRC_WEIGHT = {"A":1.0,"C":0.7,"G":0.55}`, `V_BONUS=0.25`, `K_BONUS=0.25`, `RING_RADII=(10,16,24)`, `RING_NSAMP=48`, `RING_TOL_DEG=45.0`, `RING_MIN_FRAC=0.5`.
- `_cluster_normals` (tc_boost L163-174), `ring_check` (L177-206) 그대로.
- `fuse_tc` (L322-380): `horizon_mode` 분기·`ctx["a_noy"]`·`ctx["gc"]` 참조 **삭제**(최종 운영점은 horizon 미사용), `SRC_WEIGHT`→`TC_SRC_WEIGHT`, `has_vertical_support`는 `models.hawp_corner.geometry`에서 import, `cluster_corners`는 `models.hawp_corner.geometry`에서 import. 시그니처:
  ```python
  def fuse_tc(cands, ctx, sources, vote, v_bonus=False,
              ring_mode=None, snap=None, radius=22):
  ```
- `fuse_type` (room_structure L283-310): `SRC_WEIGHT`→`BC_SRC_WEIGHT` 인자화(`weights=BC_SRC_WEIGHT`), 나머지 그대로 (`inferred` 플래그 로직 유지 — `direct = any(s in ("A","C") ...)`).
- `__init__.py`는 일단 빈 재노출(`from .fusion import fuse_tc, fuse_type, ring_check` 등) — Task 7에서 모델 클래스 추가.

- [ ] **Step 4: 통과 확인**

```bash
poetry run pytest tests/test_single_view_final_geometry.py -v
```
Expected: 전부 PASS. (`test_gravity_drop_bc_lands_near_floor_boundary`가 min_samples/min_span 때문에 None을 주면 합성 장면의 floor_y·시작점을 조정하지 말고 **왜 조건이 안 차는지 계산해서** 장면 크기를 키운다 — 임계값을 낮춰 통과시키는 것 금지.)

- [ ] **Step 5: Commit**

```bash
git add models/single_view_final tests/test_single_view_final_geometry.py
git commit -m "[feature] single_view_final 순수 기하 이식 — 중력 floor-drop·soft-vote 융합·ring 검증"
```

---

### Task 5: 후보 생성 — candidates.py (소스 A/C/D/L/E + BC)

**Files:**
- Create: `models/single_view_final/candidates.py`
- Modify: `models/tcmax_corner/__init__.py` 또는 신규 함수 배치 확인 (walledge는 candidates.py에 둠)
- Test: `tests/test_single_view_final_candidates.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import numpy as np

from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.single_view_final.candidates import (
    build_bc_candidates, build_tc_candidates, walledge_ceiling_corners,
)
from models.tcmax_corner.ceiling import ceiling_boundary_runs


def _seg(h=240, w=320, ceil_y=60, floor_y=180):
    seg = np.full((h, w), WALL, np.int64)
    seg[:ceil_y] = CEILING
    seg[floor_y:] = FLOOR
    return seg


class TestWalledgeCeiling:
    def test_vertical_line_crossing_ceiling_boundary_yields_corner(self):
        seg = _seg()
        runs = ceiling_boundary_runs(seg)
        lines = np.array([[160.0, 20.0, 160.0, 200.0]])   # 천장 경계(y=60) 관통 수직선
        scores = np.array([0.9])
        out = walledge_ceiling_corners(lines, scores, runs, 320, 240, line_thresh=0.3)
        assert len(out) == 1
        (cx, cy) = out[0]["pt"]
        assert abs(cx - 160) <= 3 and abs(cy - 60) <= 6
        assert out[0]["source"] == "D"

    def test_horizontal_line_ignored(self):
        seg = _seg()
        runs = ceiling_boundary_runs(seg)
        lines = np.array([[40.0, 60.0, 280.0, 62.0]])
        out = walledge_ceiling_corners(lines, np.array([0.9]), runs, 320, 240)
        assert out == []


class TestBuildTcCandidates:
    def test_sources_present_and_snap_attached(self):
        seg = _seg()
        ctx = {
            "seg_map": seg, "depth": np.ones(seg.shape, np.float32),
            "juncs": np.array([[160.0, 60.0]]), "jscore": np.array([0.9]),
            "lines": np.array([[160.0, 20.0, 160.0, 200.0]]),
            "lscore": np.array([0.9]),
        }
        op = dict(junc_score=0.3, wall_proximity=3, wc_dilate=18, wf_dilate=25,
                  line_thresh=0.3)
        linea_lines = np.array([[162.0, 20.0, 162.0, 200.0]])
        linea_scores = np.array([0.8])
        cands = build_tc_candidates(ctx, op, linea_lines, linea_scores)
        srcs = {c["source"] for c in cands}
        assert "A" in srcs and "D" in srcs and "L" in srcs
        # D/L 후보에 스냅 정보가 붙는다 (C 후보가 있을 때)
        dl = [c for c in cands if c["source"] in ("D", "L")]
        if any(c["source"] == "C" for c in cands):
            assert all("snap_pt" in c for c in dl)


class TestBuildBcCandidates:
    def test_junction_on_floor_boundary_with_vert_support(self):
        seg = _seg()
        ctx = {
            "seg_map": seg, "depth": np.ones(seg.shape, np.float32),
            "juncs": np.array([[160.0, 180.0]]), "jscore": np.array([0.9]),
            "lines": np.array([[160.0, 40.0, 160.0, 200.0]]),
            "lscore": np.array([0.9]),
        }
        op = dict(junc_score=0.3, wall_proximity=3, wc_dilate=18, wf_dilate=25,
                  line_thresh=0.3, vert_bc=True)
        out = build_bc_candidates(ctx, op)
        assert any(c["source"] == "A" and c["type"] == "wall-floor" for c in out)
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_single_view_final_candidates.py -v
```
Expected: FAIL (ModuleNotFoundError)

- [ ] **Step 3: 구현** (`models/single_view_final/candidates.py`)

- `walledge_ceiling_corners`: `~/cv-to-3d-reconstruction/experiment/best_work/tc_max.py`에서 함수 본문 그대로 이식 (의존 헬퍼가 있으면 함께; `seg_angle_deg` 계열은 서버 `models/hawp_corner/geometry.py` 재사용). 반환 dict에 `"source": "D"` 유지.
- `build_tc_candidates(ctx, op, linea_lines, linea_scores)`: tc_boost.py L266-315 이식. 어댑테이션:
  - `label_pair_boundary`·`cluster_corners`는 `models.hawp_corner.geometry`, `classify_junctions`는 `models.hawp_corner.corners`, `ceiling_boundary_runs`·`ceiling_polyline_corners`는 `models.tcmax_corner.ceiling`에서 import.
  - 실험 `classify_junctions`는 `depth` 위치 인자를 받지만 서버판은 안 받는다 — **서버 시그니처로 호출** (depth 인자 제거; depth는 메타데이터 전용이었음).
  - `a_noy`(y prior 해제본)와 `ctx.update(a_noy=...)`는 horizon 미사용이므로 **생성하지 않는다**. `ctx.update(runs=runs)`는 유지 (모델이 ceiling_polyline으로 재사용).
- `build_bc_candidates(ctx, op)`: room_structure.py `build_all_candidates`(L437-464)에서 **BC 관련만** 추출 — `classify_junctions(..., lines=ctx["lines"], lscore=ctx["lscore"], require_vert_for_bc=op["vert_bc"])` 호출로 소스 A의 TC/BC를 얻고, `type=="wall-floor"`만 소스 "A" 후보로 반환. (TC는 build_tc_candidates가 담당하므로 중복 생성 금지. C/N 블록 제외 — N은 미이식, C는 TC 전용.)
- `add_gravity_bc(bc_ready_tcs, ctx)`: room_structure.py L467-489 이식. 어댑테이션:
  - 인자를 "이미 융합된 TC 목록"으로 변경 (실험은 내부에서 fuse_type을 다시 돌렸다 — 서버는 모델이 fuse_tc 결과를 넘겨줌; G 생성용 TC는 **최종 융합 TC를 그대로 사용**한다. 주석으로 실험과의 차이를 남길 것: 실험은 A+C vote 0.30 융합 TC를 썼음).
  - `near_wall`(ncr_walls) 폴백 **삭제** — `has_vertical_support` 게이트만.
  - `floor_plane`은 `gravity.fit_floor_disparity_plane` 호출.
- `build_walls(tcs, bcs, K, g_vec, img_h, x_tol=28.0)`: room_structure.py L313-343 이식, `ncr_walls` 인자·루프 삭제.

- [ ] **Step 4: 통과 확인**

```bash
poetry run pytest tests/test_single_view_final_candidates.py tests/test_single_view_final_geometry.py -v
```
Expected: 전부 PASS.

- [ ] **Step 5: Commit**

```bash
git add models/single_view_final tests/test_single_view_final_candidates.py
git commit -m "[feature] single_view_final 후보 생성 이식 — A/C/D/L/E TC·A/G BC·벽선 조립"
```

---

### Task 6: 무거운 추론 래퍼 — LINEA subprocess·NormalBae·GeoCalib·DAV2

**Files:**
- Create: `models/single_view_final/linea_worker.py` (subprocess 전용 스크립트)
- Create: `models/single_view_final/stages.py` (in-process 래퍼: depth/normal/geocalib/linea 호출)
- Test: `tests/test_single_view_final_stages.py` (GPU/가중치 없으면 skip)

- [ ] **Step 1: linea_worker.py 작성** (실험 linea_infer.py 이식 — 경로만 교체)

```python
"""LINEA (ICIP 2025) 배치 추론 — **독립 프로세스 전용** 스크립트.

LINEA 저장소는 서버의 top-level `models` 패키지와 같은 패키지명을 쓰므로
같은 프로세스에서 import 하면 충돌한다. 이 스크립트는 LINEA 만 import 하고,
stages.run_linea() 가 subprocess 로 호출한다.

입력: --jobs jobs.json = [{"image": <png path>, "out": <npz path>}, ...]
출력: 각 out 에 npz(lines Nx4 원본좌표, scores N)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

SERVER_ROOT = Path(__file__).resolve().parents[2]
LINEA_ROOT = SERVER_ROOT / "models" / "vendor" / "linea"
sys.path.insert(0, str(LINEA_ROOT))

from util.slconfig import SLConfig  # noqa: E402

CONFIG = LINEA_ROOT / "configs" / "linea" / "linea_hgnetv2_l.py"

_TF = T.Compose([
    T.Resize((640, 640)),
    T.ToTensor(),
    T.Normalize(mean=[0.538, 0.494, 0.453], std=[0.257, 0.263, 0.273]),
])


def build_model(weights: str, device):
    from models.registry import MODULE_BUILD_FUNCS  # LINEA 의 models 패키지

    cfg = SLConfig.fromfile(str(CONFIG))
    if "HGNetv2" in cfg.backbone:
        cfg.pretrained = False
    cfg.multiscale = None
    build_func = MODULE_BUILD_FUNCS.get(cfg.modelname)
    model, postprocessor = build_func(cfg)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(state)
    model = model.deploy().to(device).eval()
    postprocessor = postprocessor.deploy()
    return model, postprocessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, post = build_model(args.weights, device)
    for job in jobs:
        im = Image.open(job["image"]).convert("RGB")
        w, h = im.size
        with torch.no_grad():
            out = model(_TF(im).unsqueeze(0).to(device))
            lines, scores = post(out, torch.tensor([[w, h]]).to(device))
        np.savez_compressed(job["out"],
                            lines=lines[0].cpu().numpy().astype(np.float32),
                            scores=scores[0].cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
```
(실험판의 `Wrapped` 클래스는 deploy 후 post 를 분리 호출해도 동일 — 실험 linea_infer.py L64-80과 출력 등가성을 유지할 것. 확신 없으면 Wrapped 패턴 그대로 복사.)

- [ ] **Step 2: stages.py 작성**

```python
"""단일뷰 최종 전략의 무거운 추론 스테이지 — 로드→추론→해제 (8GB VRAM 예산).

각 함수는 자체적으로 모델을 로드하고 결과만 남기고 해제한다. 요청당 비용은 크지만
상주 메모리가 0 — 서버의 '미상주' 운영 방침(CLAUDE.md Known Issues)과 일치한다.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

_VENDOR = Path(__file__).resolve().parents[1] / "vendor"


def run_depth(rgb: np.ndarray, checkpoint: str, device) -> np.ndarray:
    """DAV2 vitl disparity + bilateral smoothing (room_structure.stage_base 와 동일)."""
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from depth_anything_v2.dpt import DepthAnythingV2

    cfg = {"encoder": "vitl", "features": 256,
           "out_channels": [256, 512, 1024, 1024]}
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(device).eval()
    try:
        with torch.no_grad():
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # infer_image 는 BGR 가정
            depth = model.infer_image(bgr)
    finally:
        del model
        torch.cuda.empty_cache()
    return cv2.bilateralFilter(depth.astype(np.float32), d=9,
                               sigmaColor=0.05, sigmaSpace=20)


def run_normal(rgb: np.ndarray, device) -> np.ndarray:
    """NormalBae 법선 맵 → 단위벡터 float32 (H,W,3). 입력 해상도로 리사이즈."""
    from controlnet_aux import NormalBaeDetector
    from PIL import Image

    model = NormalBaeDetector.from_pretrained("lllyasviel/Annotators").to(device)
    try:
        h, w = rgb.shape[:2]
        arr = np.array(model(Image.fromarray(rgb)))
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    finally:
        del model
        torch.cuda.empty_cache()
    nrm = arr.astype(np.float32) / 127.5 - 1.0
    return nrm / (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-9)


def run_geocalib(rgb: np.ndarray, device) -> dict:
    """GeoCalib → {"f","K","gravity","roll_deg","pitch_deg"} (room_structure.stage_geocalib)."""
    from geocalib import GeoCalib

    gc = GeoCalib().to(device)
    try:
        ten = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
        res = gc.calibrate(ten)
        cam, grav = res["camera"], res["gravity"]
        return {"f": float(cam.f[0, 0]), "K": cam.K[0].tolist(),
                "gravity": grav.vec3d[0].tolist(),
                "roll_deg": float(torch.rad2deg(grav.roll)),
                "pitch_deg": float(torch.rad2deg(grav.pitch))}
    finally:
        del gc
        torch.cuda.empty_cache()


def run_linea(rgbs: list[np.ndarray], weights: str,
              thresh: float = 0.40) -> list[tuple[np.ndarray, np.ndarray]]:
    """LINEA subprocess 배치 추론 → [(lines Nx4, scores N)] (thresh 필터 적용)."""
    worker = Path(__file__).with_name("linea_worker.py")
    out = []
    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for i, rgb in enumerate(rgbs):
            img_p = Path(td) / f"{i}.png"
            cv2.imwrite(str(img_p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            jobs.append({"image": str(img_p), "out": str(Path(td) / f"{i}.npz")})
        jobs_p = Path(td) / "jobs.json"
        jobs_p.write_text(json.dumps(jobs))
        subprocess.run([sys.executable, str(worker), "--jobs", str(jobs_p),
                        "--weights", weights], check=True)
        for job in jobs:
            d = np.load(job["out"])
            keep = d["scores"] >= thresh
            out.append((d["lines"][keep], d["scores"][keep]))
    return out
```

- [ ] **Step 3: GPU 스모크 테스트 작성** (`tests/test_single_view_final_stages.py`)

```python
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path("checkpoints/linea_hgnetv2_l.pth").exists()
    or not Path("checkpoints/depth_anything_v2_vitl.pth").exists(),
    reason="GPU/가중치 필요 (실 추론 스모크)",
)


@pytest.fixture(scope="module")
def rgb():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (240, 320, 3), np.uint8)


def test_run_depth(rgb):
    from models.single_view_final.stages import run_depth
    d = run_depth(rgb, "checkpoints/depth_anything_v2_vitl.pth", "cuda")
    assert d.shape == rgb.shape[:2] and np.isfinite(d).all()


def test_run_normal(rgb):
    from models.single_view_final.stages import run_normal
    n = run_normal(rgb, "cuda")
    assert n.shape == (*rgb.shape[:2], 3)
    assert np.allclose(np.linalg.norm(n, axis=2), 1.0, atol=1e-3)


def test_run_geocalib(rgb):
    from models.single_view_final.stages import run_geocalib
    gc = run_geocalib(rgb, "cuda")
    assert set(gc) >= {"f", "K", "gravity"} and len(gc["gravity"]) == 3


def test_run_linea(rgb):
    from models.single_view_final.stages import run_linea
    (lines, scores), = run_linea([rgb], "checkpoints/linea_hgnetv2_l.pth")
    assert lines.ndim == 2 and lines.shape[1] == 4 and len(lines) == len(scores)
```

- [ ] **Step 4: 실행 + VRAM 확인**

```bash
poetry run pytest tests/test_single_view_final_stages.py -v
```
Expected: GPU 환경에서 4개 PASS (첫 실행은 NormalBae HF 다운로드로 느릴 수 있음). 실패 시 systematic-debugging — 특히 LINEA subprocess 의 stderr 를 캡처해 원인 확인 (`subprocess.run(..., capture_output=True)`로 임시 전환).

- [ ] **Step 5: Commit**

```bash
git add models/single_view_final tests/test_single_view_final_stages.py
git commit -m "[feature] single_view_final 추론 스테이지 — DAV2·NormalBae·GeoCalib·LINEA(subprocess)"
```

---

### Task 7: `SingleViewFinalModel` 오케스트레이션

**Files:**
- Create: `models/single_view_final/model.py`
- Modify: `models/single_view_final/__init__.py`
- Test: `tests/test_single_view_final_model.py`

- [ ] **Step 1: 실패하는 테스트 작성** — 스테이지를 몽키패치해 조립 로직만 검증

```python
import numpy as np
import pytest

from models.hawp_corner.labels import CEILING, FLOOR, WALL


@pytest.fixture
def model(monkeypatch):
    from models.single_view_final.model import SingleViewFinalModel

    m = SingleViewFinalModel()
    h, w = 240, 320
    seg = np.full((h, w), WALL, np.int64)
    seg[:60] = CEILING
    seg[180:] = FLOOR
    depth = np.tile(np.linspace(0.2, 1.0, h)[:, None], (1, w)).astype(np.float32)
    # seg/HAWP/스테이지 전부 결정적 fake 로 대체 (GPU 불필요)
    monkeypatch.setattr(m, "_segment", lambda rgb: seg)
    monkeypatch.setattr(
        "models.single_view_final.model.infer_hawp",
        lambda *a, **k: (np.array([[160.0, 60.0], [160.0, 180.0]]),
                         np.array([0.9, 0.9]),
                         np.array([[160.0, 20.0, 160.0, 220.0]]),
                         np.array([0.9])))
    monkeypatch.setattr("models.single_view_final.model.run_depth",
                        lambda rgb, ckpt, dev: depth)
    nrm = np.zeros((h, w, 3), np.float32)
    nrm[:120, :160] = [1, 0, 0]; nrm[:120, 160:] = [0, 1, 0]; nrm[120:] = [0, 0, 1]
    monkeypatch.setattr("models.single_view_final.model.run_normal",
                        lambda rgb, dev: nrm)
    monkeypatch.setattr(
        "models.single_view_final.model.run_geocalib",
        lambda rgb, dev: {"f": 300.0,
                          "K": [[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]],
                          "gravity": [0.0, 1.0, 0.0],
                          "roll_deg": 0.0, "pitch_deg": 0.0})
    monkeypatch.setattr(
        "models.single_view_final.model.run_linea",
        lambda rgbs, ckpt: [(np.array([[162.0, 20.0, 162.0, 220.0]]),
                             np.array([0.8])) for _ in rgbs])
    m._loaded = True  # seg/HAWP 로드 생략 (fake 주입)
    return m


class TestSingleViewFinalModel:
    def test_layout_dict_contract(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        assert set(out) >= {"vertices", "edges"}
        for v in out["vertices"]:
            assert set(v) >= {"id", "x", "y", "z"} and v["z"] == 0.0
        ids = {v["id"] for v in out["vertices"]}
        for e in out["edges"]:
            assert e["start"] in ids and e["end"] in ids

    def test_detects_tc_and_bc(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        types = [v["type"] for v in out["structure"]["corners"]]
        assert "wall-ceiling" in types and "wall-floor" in types

    def test_structure_extras_present(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        st = out["structure"]
        assert "ceiling_polyline" in st and "wall_edges" in st and "camera" in st
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_single_view_final_model.py -v
```
Expected: FAIL

- [ ] **Step 3: 구현** (`models/single_view_final/model.py`)

`HawpCornerModel` 상속 (tcmax 패턴). 핵심 구조:

```python
"""SingleViewFinalModel — 단일뷰 최종 운영점 (tc_boost + room_structure).

TC: A(HAWP junction)+C(천장 폴리라인)+D(HAWP 수직선∩천장)+L(LINEA 수직선∩천장)
    +E(LINEA 끝점) 5소스 soft-vote, ring(psoft) 법선 검증. real vote 0.60.
BC: A(HAWP junction, vert_bc 게이트) + G(GeoCalib 중력 floor-drop) vote 0.30.
실험 근거: real F1 0.623 (TC 0.636 / BC 0.588) — REPORT_HYBRID.md.

스테이지 순서 (8GB VRAM — 로드→추론→해제 순차):
  seg+HAWP(상주, load()시) → DAV2 depth → LINEA(subprocess) → NormalBae → GeoCalib
"""
import uuid

import cv2
import numpy as np

from models.hawp_corner.geometry import label_pair_boundary
from models.hawp_corner.inference import infer_hawp
from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.hawp_corner.model import HawpCornerModel

from .candidates import (add_gravity_bc, build_bc_candidates,
                         build_tc_candidates, build_walls)
from .fusion import BC, TC, fuse_tc, fuse_type
from .gravity import fit_floor_disparity_plane
from .stages import run_depth, run_geocalib, run_linea, run_normal


class SingleViewFinalModel(HawpCornerModel):
    def __init__(self, scales=(512, 768, 1024), hflip=True,
                 junc_score=0.3, line_thresh=0.3, wall_proximity=3,
                 wc_dilate=18, wf_dilate=25, vert_bc=True,
                 tc_sources=("A", "C", "D", "L", "E"), tc_vote=0.60,
                 ring_mode="psoft", snap=None,
                 bc_sources=("A", "G"), bc_vote=0.30,
                 depth_checkpoint="checkpoints/depth_anything_v2_vitl.pth",
                 linea_checkpoint="checkpoints/linea_hgnetv2_l.pth"):
        super().__init__(scales=scales, hflip=hflip, line_corners=False,
                         junc_score=junc_score, line_thresh=line_thresh,
                         wall_proximity=wall_proximity)
        ...  # 위 인자 전부 self 에 저장
```

`_predict_single(rgb)` 순서 (한 이미지):
1. `seg_map = self._segment(rgb)`; `infer_hawp(gray, ...)` — 부모 로직 그대로.
2. `depth = run_depth(rgb, self.depth_checkpoint, self.device)`
3. `(linea_lines, linea_scores), = run_linea([rgb], self.linea_checkpoint)`
4. `ctx = {"seg_map", "depth", "juncs", "jscore", "lines", "lscore"}` 구성 → `tc_cands = build_tc_candidates(ctx, op, linea_lines, linea_scores)` (op은 self 설정으로 구성)
5. `ctx["nrm"] = run_normal(rgb, self.device)`; `ctx["struct_mask"] = (seg==WALL)|(seg==CEILING)`
6. `tcs = fuse_tc(tc_cands, ctx, set(self.tc_sources), self.tc_vote, ring_mode=self.ring_mode, snap=self.snap)`
7. `gc = run_geocalib(rgb, self.device)`; `bc_cands = build_bc_candidates(ctx, op)`; `bc_cands += add_gravity_bc(tcs, {**ctx, "gc": gc})`
8. `bcs = fuse_type(bc_cands, set(self.bc_sources), self.bc_vote)`
9. `walls = build_walls(tcs, bcs, np.array(gc["K"], np.float32), np.array(gc["gravity"], np.float32), seg_map.shape[0])`
10. layout dict 조립:
    - `vertices`: TC+BC 코너, z=0.0 (Phase 1 은 2D — CLAUDE.md 계약).
    - `edges`: (a) 각 wall 의 top(TC)↔bot(BC) — `bc_idx` 가 있는 wall 만 vertex 연결, (b) TC 를 x순 인접 연결(천장 아웃라인, tcmax 패턴), (c) BC 를 x순 인접 연결(바닥 아웃라인).
    - `structure` (추가 메타, Task 10 mapper 확장 대상):
      ```python
      {"corners": [{"pt", "type", "score", "sources", "inferred"} ...],
       "ceiling_polyline": [run.tolist() for run in ctx.get("runs", [])],
       "floor_polyline": [],   # NCR 미이식 — 빈 목록 (출처 주석)
       "wall_edges": [{"top": [...], "bot": [...], "src": w["src"]} for w in walls],
       "camera": {"f": gc["f"], "K": gc["K"], "gravity": gc["gravity"],
                  "roll_deg": gc["roll_deg"], "pitch_deg": gc["pitch_deg"]}}
      ```
    - `predict_batch` 는 `_loaded`/부모 가드와 fake 주입 테스트가 공존하도록: `self._hawp is None and not getattr(self, "_loaded", False)` 일 때만 RuntimeError.
11. `__init__.py` 에 `SingleViewFinalModel` 재노출.

**중요**: `detect_view`(hybrid_consensus.py L107-126)가 쓰는 후보 풀도 여기서 노출한다 — `_predict_single` 을 내부적으로 `_detect(rgb) -> (tcs, bcs, tc_cands, bc_cands, ctx, gc)` 로 분리하고 `_predict_single` 은 그 결과를 layout dict 로 포장만 한다. Task 9 의 멀티뷰가 `_detect` 를 재사용한다.

- [ ] **Step 4: 통과 확인 + 전체 회귀**

```bash
poetry run pytest tests/test_single_view_final_model.py tests/test_single_view_final_geometry.py tests/test_single_view_final_candidates.py -v
poetry run ruff check models/single_view_final
```

- [ ] **Step 5: Commit**

```bash
git add models/single_view_final tests/test_single_view_final_model.py
git commit -m "[feature] SingleViewFinalModel — 단일뷰 최종 운영점 오케스트레이션 (real F1 0.623 이식)"
```

---

### Task 8: `FinalSingleViewStrategy` + DI/설정 등록

**Files:**
- Create: `app/infrastructure/ai/single_view_final_impl.py`
- Modify: `app/infrastructure/ai/__init__.py`
- Modify: `app/core/config.py` (`linea_checkpoint`, `depth_checkpoint` 기본값 변경 여부 확인)
- Modify: `app/core/dependencies.py` (`_build_layout_strategy`)
- Test: `tests/test_single_view_final_strategy.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import numpy as np
import pytest

from app.core.exceptions import ModelInferenceError
from app.infrastructure.ai import FinalSingleViewStrategy


class TestFinalSingleViewStrategy:
    @pytest.mark.asyncio
    async def test_predict_without_load_raises(self):
        s = FinalSingleViewStrategy()
        with pytest.raises(ModelInferenceError):
            await s.predict(np.zeros((10, 10, 3), np.uint8))

    @pytest.mark.asyncio
    async def test_predict_batch_delegates(self):
        s = FinalSingleViewStrategy()

        class FakeModel:
            def predict_batch(self, images):
                return [{"vertices": [], "edges": []} for _ in images]

        s._model = FakeModel()
        out = await s.predict_batch([np.zeros((10, 10, 3), np.uint8)] * 2)
        assert len(out) == 2


def test_di_builds_single_view_final(monkeypatch):
    from app.core import dependencies as deps
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "layout_strategy", "single_view_final")
    s = deps._build_layout_strategy()
    assert type(s).__name__ == "FinalSingleViewStrategy"
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_single_view_final_strategy.py -v
```

- [ ] **Step 3: 구현**

`single_view_final_impl.py` — `hawp_corner_impl.py`(같은 디렉터리)를 본떠 작성:
```python
import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.layout_base import AbstractLayoutStrategy


class FinalSingleViewStrategy(AbstractLayoutStrategy):
    """단일뷰 최종 전략 (tc_boost TC + room_structure BC) layout 구현.

    layout_checkpoint = HAWP .pth, seg_checkpoint = Mask2Former 디렉터리.
    DAV2/LINEA 가중치는 settings.depth_checkpoint / settings.linea_checkpoint.
    GeoCalib·NormalBae 는 자동 로드(torch hub / HF 캐시).
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.single_view_final import SingleViewFinalModel

            settings = get_settings()
            m = SingleViewFinalModel(
                depth_checkpoint=settings.depth_checkpoint,
                linea_checkpoint=settings.linea_checkpoint,
            )
            await asyncio.to_thread(m.load, checkpoint_path, settings.seg_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"단일뷰 최종 모델 로드 실패: {checkpoint_path}") from e

    async def predict(self, image: np.ndarray) -> dict:
        results = await self.predict_batch([image])
        return results[0]

    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("FinalSingleView", image_count=len(images)):
                return await asyncio.to_thread(self._model.predict_batch, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("단일뷰 최종 추론 실패") from e
```
- `config.py`: `linea_checkpoint: str = "checkpoints/linea_hgnetv2_l.pth"` 추가, `depth_checkpoint` 기본값을 `"checkpoints/depth_anything_v2_vitl.pth"` 로 갱신 (기존 mock 경로는 mock depth 가 파일을 읽지 않으므로 무해 — `models/mock_depth.py` 확인 후 진행).
- `dependencies.py` `_build_layout_strategy` 에 분기 추가:
  ```python
  if name == "single_view_final":
      return FinalSingleViewStrategy()
  ```
- `app/infrastructure/ai/__init__.py` 재노출 추가.

- [ ] **Step 4: 통과 확인 + 전체 회귀**

```bash
poetry run pytest tests/test_single_view_final_strategy.py -v && poetry run pytest -q
poetry run mypy app && poetry run ruff check .
```

- [ ] **Step 5: Commit**

```bash
git add app tests/test_single_view_final_strategy.py
git commit -m "[feature] FinalSingleViewStrategy DI 등록 — LAYOUT_STRATEGY=single_view_final"
```

---

### Task 9: `models/hybrid_consensus` 합의 기하 (순수 numpy)

**Files:**
- Create: `models/hybrid_consensus/__init__.py`
- Create: `models/hybrid_consensus/consensus.py`
- Test: `tests/test_hybrid_consensus_geometry.py`

- [ ] **Step 1: 실패하는 테스트 작성** — 합성 2뷰 카메라로 기하 검증

```python
import numpy as np

from models.hybrid_consensus.consensus import (
    _ray, _ray_plane, consensus_cluster, lift_detections,
)

TC, BC = "wall-ceiling", "wall-floor"


def _two_view_setup():
    """정면/우측 두 뷰. world_points 는 z=3 평면(정면 뷰 기준)."""
    H, W = 100, 100
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    I = np.hstack([np.eye(3), np.zeros((3, 1))])          # 뷰0: world=cam
    R1 = np.eye(3); t1 = np.array([[-1.0], [0], [0]])     # 뷰1: x 로 1 이동
    extr = np.stack([I, np.hstack([R1, t1])])
    intr = np.stack([K, K])
    wp = np.zeros((2, H, W, 3))
    for i, (R, t) in enumerate([(np.eye(3), np.zeros(3)), (R1, t1[:, 0])]):
        us, vs = np.meshgrid(np.arange(W), np.arange(H))
        z = 3.0
        x = (us - 50) / 100 * z
        y = (vs - 50) / 100 * z
        cam = np.stack([x, y, np.full_like(x, z)], -1)
        wp[i] = (cam - t) @ R  # world = R^T (cam - t), R=I 이므로 단순화
    return {"world_points": wp, "extr": extr, "intr": intr, "conf": None}, (W, H)


class TestRayPlane:
    def test_ray_hits_floor_plane(self):
        C, d = _ray(np.eye(3), np.zeros(3), np.eye(3), 0.0, 0.0)
        # 평면 y = 2 (n=[0,1,0], off=-2), ray dir=(0,0,1) 은 미교차
        assert _ray_plane(C, d, (np.array([0.0, 1.0, 0]), -2.0)) is None

    def test_ray_down_hits(self):
        C = np.zeros(3); d = np.array([0.0, 1.0, 0.0])
        X = _ray_plane(C, d, (np.array([0.0, 1.0, 0.0]), -2.0))
        assert X is not None and abs(X[1] - 2.0) < 1e-9


class TestLiftAndCluster:
    def test_same_corner_two_views_clusters_to_one(self):
        Z, (W, H) = _two_view_setup()
        # world (0.5, -0.5, 3) 을 두 뷰에 투영한 픽셀
        det0 = {"pt": (int(50 + 0.5 / 3 * 100), int(50 - 0.5 / 3 * 100)),
                "type": TC, "inferred": False}
        det1 = {"pt": (int(50 + 1.5 / 3 * 100), int(50 - 0.5 / 3 * 100)),
                "type": TC, "inferred": False}
        lifted, passthrough = lift_detections(
            [[det0], [det1]], Z, None, [(W, H), (W, H)], None)
        assert len(lifted) == 2 and passthrough == []
        clusters = consensus_cluster(lifted, r3d=0.3)
        assert len(clusters) == 1 and clusters[0]["n"] == 2

    def test_view_disjoint_clustering(self):
        Z, (W, H) = _two_view_setup()
        # 같은 뷰의 아주 가까운 두 검출은 한 클러스터로 병합 금지
        d1 = {"pt": (50, 50), "type": TC, "inferred": False}
        d2 = {"pt": (51, 50), "type": TC, "inferred": False}
        lifted, _ = lift_detections([[d1, d2], []], Z, None, [(W, H), (W, H)], None)
        clusters = consensus_cluster(lifted, r3d=1.0)
        assert len(clusters) == 2
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_hybrid_consensus_geometry.py -v
```

- [ ] **Step 3: 구현** (`models/hybrid_consensus/consensus.py`)

hybrid_consensus.py에서 이식 (전부 순수 numpy — 그대로 복사 후 import만 정리):
- `_ray` (L133-137), `_ray_plane` (L140-146)
- `lift_detections` (L149-175)
- `consensus_cluster` (L178-201)
- `cluster_visibility` (L204-224)
- `assemble_hybrid` (L227-284)
- `project_to_views` 는 이식하지 않는다 (k2 모드는 실험 비교용 — 서버는 hybrid 모드만).
- 모듈 상수 `TC = "wall-ceiling"`, `BC = "wall-floor"`.
- `lift_detections` 의 `seg_maps` 인자는 실험에서도 미사용 — 시그니처 유지하되 주석으로 명시(혹은 제거 후 호출부 일치 — 제거 권장).

- [ ] **Step 4: 통과 확인**

```bash
poetry run pytest tests/test_hybrid_consensus_geometry.py -v
```

- [ ] **Step 5: Commit**

```bash
git add models/hybrid_consensus tests/test_hybrid_consensus_geometry.py
git commit -m "[feature] hybrid_consensus 합의 기하 이식 — 3D lift·view-disjoint 클러스터·증거 인지 병합"
```

---

### Task 10: `HybridConsensusModel` + `HybridConsensusStrategy`

**Files:**
- Create: `models/hybrid_consensus/model.py`
- Modify: `models/hybrid_consensus/__init__.py`
- Create: `app/infrastructure/ai/hybrid_consensus_impl.py`
- Modify: `app/infrastructure/ai/__init__.py`, `app/core/dependencies.py`, `app/core/config.py`(주석)
- Test: `tests/test_hybrid_consensus_model.py`

- [ ] **Step 1: 실패하는 테스트 작성** — VGGT/단일뷰를 fake 로 주입해 계약 검증

```python
import numpy as np
import pytest


@pytest.fixture
def model(monkeypatch):
    from models.hybrid_consensus.model import HybridConsensusModel

    m = HybridConsensusModel()
    H, W = 100, 100
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    extr = np.stack([np.hstack([np.eye(3), np.zeros((3, 1))]),
                     np.hstack([np.eye(3), np.array([[-1.0], [0], [0]])])])
    wp = np.full((2, H, W, 3), 0.0)
    wp[..., 2] = 3.0
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    for i in range(2):
        t = extr[i][:, 3]
        wp[i, ..., 0] = (us - 50) / 100 * 3.0 - t[0]
        wp[i, ..., 1] = (vs - 50) / 100 * 3.0
    monkeypatch.setattr(
        "models.hybrid_consensus.model.run_vggt",
        lambda paths: {"world_points": wp, "conf": None,
                       "extr": extr, "intr": np.stack([K, K]),
                       "images": np.zeros((2, H, W, 3), np.uint8), "HW": (H, W)})

    seg = np.full((H, W), 0, np.int64)   # WALL
    seg[70:] = 3                          # FLOOR
    tc = {"pt": (60, 30), "type": "wall-ceiling", "inferred": False}
    bc = {"pt": (60, 70), "type": "wall-floor", "inferred": False}
    fake_pool = {"wall-ceiling": [(60.0, 30.0)], "wall-floor": [(60.0, 70.0)]}
    monkeypatch.setattr(m, "_detect_view", lambda rgb: ([tc, bc], seg, fake_pool))
    m._loaded = True
    return m


class TestHybridConsensusModel:
    def test_registration_contract(self, model):
        imgs = [np.zeros((100, 100, 3), np.uint8)] * 2
        out = model.reconstruct(imgs)
        assert set(out) >= {"vertices", "edges", "views", "meta"}
        ids = {v["id"] for v in out["vertices"]}
        for e in out["edges"]:
            assert e["start"] in ids and e["end"] in ids
        for view in out["views"]:
            assert set(view) >= {"image_index", "vertex_id", "x", "y"}
            assert view["vertex_id"] in ids
        assert out["meta"] is None or set(out["meta"]) >= {
            "views", "floor_plane", "v_up"}

    def test_empty_input(self, model):
        out = model.reconstruct([])
        assert out == {"vertices": [], "edges": [], "views": [], "meta": None}
```

- [ ] **Step 2: 실패 확인**

```bash
poetry run pytest tests/test_hybrid_consensus_model.py -v
```

- [ ] **Step 3: `HybridConsensusModel` 구현**

hybrid_consensus.py main 루프(L410-471)의 세트 처리 로직을 `reconstruct(images)` 메서드로 재구성. `VggtReconModel`(`models/vggt_recon/model.py`)의 reconstruct 를 골격 참고 (임시 PNG → run_vggt → meta 조립이 동일 패턴):

```python
class HybridConsensusModel:
    """뷰별 단일뷰 최종 검출 × VGGT 3D 합의 병합 → registration 계약 dict.

    파이프라인 (hybrid_consensus.py 이식):
      1) 뷰마다 SingleViewFinalModel._detect 로 TC/BC 2D + 후보 풀
      2) VGGT 1 forward → world_points + 카메라 (즉시 해제, seg CPU 오프로드 불필요
         — 단일뷰 스테이지가 전부 비상주라 VGGT 단독 점유)
      3) 바닥 RANSAC 평면 (seg 리사이즈 → FLOOR 점군, vggt_recon.fit_plane_ransac)
      4) lift(가려진 BC 는 ray∩바닥평면) → view-disjoint 3D 클러스터
      5) assemble_hybrid — 원 검출 유지·확신 FP 제거·후보 승격 transfer
      6) 클러스터 median = 3D vertices, per-view 2D = views, 카메라/평면 = meta
    """
    def __init__(self, r3d_frac=0.035, single_view_kwargs=None): ...
    def load(self, hawp_ckpt, seg_dir, device=None): ...  # SingleViewFinalModel.load 위임
    def _detect_view(self, rgb):  # SingleViewFinalModel._detect 어댑터
        ...
    def reconstruct(self, images: list[np.ndarray]) -> dict: ...
```
구현 세부:
- 3D vertices = 채택된 클러스터(assemble_hybrid 가 제거하지 않은 것)의 `X` median. **edges** 는 `VggtReconModel._to_layout` 의 아웃라인 로직 대신 단순화: 클러스터 type 별로 — 같은 (TC,BC) 클러스터 쌍 중 v_up 직교 평면 거리 최소·임계 이내 → 수직 모서리 edge, TC 끼리·BC 끼리는 v_up 직교 투영 1D 정렬 인접 연결 (아웃라인). v_up 은 바닥 평면 법선(위쪽 부호 보정 — vggt_recon model.py L131-132 패턴).
- `views` = per-view 2D 검출 (assemble_hybrid 결과 + passthrough) 을 `{"image_index", "vertex_id", "x", "y"}` 로 — 각 항목의 소속 클러스터 vertex id 를 추적한다 (assemble_hybrid 를 약간 수정해 `cluster` 참조를 pop 하기 전에 vertex id 매핑; 이식 시 `d.pop("cluster")` 대신 id 로 치환).
- `meta` = vggt_recon 과 동일 스키마 (`views`(카메라)/`floor_plane`/`ceil_plane`(None 허용)/`v_up`).
- 좌표 스케일: 검출은 원본 이미지 좌표, VGGT 는 (H,W) 처리 해상도 — `det_sizes` 변환을 실험 코드 그대로 유지.
- r3d = `r3d_frac × 점군 5-95 percentile 대각` (L448-450 그대로).

- [ ] **Step 4: `HybridConsensusStrategy` + DI**

`hybrid_consensus_impl.py` 는 `vggt_registration_impl.py` 를 본떠 작성 — `load_model` 에서 `HybridConsensusModel().load(settings.layout_checkpoint, settings.seg_checkpoint)` (HAWP ckpt = layout_checkpoint 재사용), `register(images, depth_maps, layouts)` 는 images 만 사용. `measure("HybridConsensus", image_count=...)`. `dependencies.py` `_build_registration_strategy` 에:
```python
if name == "hybrid_consensus":
    return HybridConsensusStrategy()
```
계약 준수 테스트를 `tests/test_hybrid_consensus_model.py` 에 추가 (strategy 가드/위임 — Task 8 Step 1 패턴).

- [ ] **Step 5: 통과 확인 + 회귀**

```bash
poetry run pytest tests/test_hybrid_consensus_model.py -v && poetry run pytest -q
poetry run mypy app && poetry run ruff check .
```

- [ ] **Step 6: Commit**

```bash
git add models/hybrid_consensus app tests/test_hybrid_consensus_model.py
git commit -m "[feature] HybridConsensusStrategy — 단일뷰 최종×VGGT 3D 합의 registration (REGISTRATION_STRATEGY=hybrid_consensus)"
```

---

### Task 11: Mapper 확장 — structure 메타 (ceiling_polyline/floor_polyline/wall_edges)

**Files:**
- Modify: `app/infrastructure/ai/mappers.py`
- Test: `tests/test_repository_mapping.py` 또는 신규 `tests/test_layout_mapper_structure.py`

- [ ] **Step 1: 현행 사용처 조사**

```bash
grep -rn "LayoutMapper" app | grep -v mappers.py
```
`LayoutMapper.map()` 소비자(facade/use case)를 확인하고, `structure` 키가 layout dict 에 있어도 **기존 경로가 깨지지 않는지** 확인한다 (`map()` 은 vertices/edges 만 읽으므로 기본적으로 안전).

- [ ] **Step 2: 실패하는 테스트 작성**

```python
from app.infrastructure.ai.mappers import LayoutMapper


class TestStructureMeta:
    def test_to_structure_meta_passthrough(self):
        raw = {"vertices": [], "edges": [],
               "structure": {"ceiling_polyline": [[[0, 1], [2, 3]]],
                             "floor_polyline": [],
                             "wall_edges": [{"top": [1, 2], "bot": [1, 9], "src": "fused"}],
                             "camera": {"f": 300.0}}}
        meta = LayoutMapper.to_structure_meta(raw)
        assert meta["ceiling_polyline"] == [[[0, 1], [2, 3]]]
        assert meta["wall_edges"][0]["src"] == "fused"

    def test_absent_structure_returns_none(self):
        assert LayoutMapper.to_structure_meta({"vertices": [], "edges": []}) is None

    def test_map_ignores_structure(self):
        raw = {"vertices": [], "edges": [], "structure": {"ceiling_polyline": []}}
        v, e = LayoutMapper.map(raw)
        assert v == [] and e == []
```

- [ ] **Step 3: 구현**

`LayoutMapper` 에 classmethod 추가 — DTO 신설 없이 dict passthrough (소비자가 생기면 그때 Pydantic 화, YAGNI):
```python
    @staticmethod
    def to_structure_meta(raw: dict) -> dict | None:
        """단일뷰 최종 전략의 구조 메타(폴리라인/벽선/카메라) — 있으면 그대로 전달.

        recon_meta 처럼 JSON 컬럼 저장을 상정한 opaque dict. 소비 계약이 생기기
        전까지 스키마 강제를 하지 않는다 (layout dict 계약의 하위호환 확장).
        """
        st = raw.get("structure")
        if not st:
            return None
        return {"ceiling_polyline": st.get("ceiling_polyline", []),
                "floor_polyline": st.get("floor_polyline", []),
                "wall_edges": st.get("wall_edges", []),
                "camera": st.get("camera")}
```

- [ ] **Step 4: 통과 + 회귀**

```bash
poetry run pytest tests/test_layout_mapper_structure.py tests/test_repository_mapping.py -v
```

- [ ] **Step 5: Commit**

```bash
git add app/infrastructure/ai/mappers.py tests/test_layout_mapper_structure.py
git commit -m "[feature] LayoutMapper structure 메타 passthrough — 폴리라인·벽선·카메라"
```

---

### Task 12: 통합 검증 — real_rooms 정합성(parity) + end-to-end

**Files:**
- Create: `scripts/eval_singleview_parity.py`
- Test: 수동 실행 (GPU 필요 — pytest 에 넣지 않는다)

- [ ] **Step 1: parity 스크립트 작성**

실험의 GT 라벨(`~/cv-to-3d-reconstruction/data/labels/real_rooms/real__*.json`, room1 4장)로 서버 `SingleViewFinalModel` 을 평가해 실험 수치(TC F1 0.636 / BC 0.588 / 전체 0.623, tol=40, max_side=1280)와 비교한다.

```python
"""단일뷰 최종 전략 이식 parity 검증 — 실험 real 평가 재현.

실행: poetry run python scripts/eval_singleview_parity.py
기준: 실험 REPORT_HYBRID 운영점 real 4장, tol=40, max_side=1280
     TC F1 0.636 / BC F1 0.588 / 전체 0.623 (완전 일치 기대 — 동일 코드 경로)
"""
import json
from pathlib import Path

import cv2
import numpy as np

EXP = Path.home() / "cv-to-3d-reconstruction"
TOL, MAX_SIDE = 40.0, 1280
TC, BC = "wall-ceiling", "wall-floor"


def downscale(raw):
    if max(raw.shape[:2]) > MAX_SIDE:
        s = MAX_SIDE / max(raw.shape[:2])
        img = cv2.resize(raw, (round(raw.shape[1] * s), round(raw.shape[0] * s)))
        return img, img.shape[1] / raw.shape[1]
    return raw, 1.0


def match(dets, gts, tol):
    """실험 eval_s3d_perspective.match_corners 와 동일한 greedy NN 매칭."""
    used, tp = set(), 0
    for d in dets:
        best_d, best_i = 1e9, -1
        for i, g in enumerate(gts):
            if i in used:
                continue
            dist = float(np.hypot(d[0] - g[0], d[1] - g[1]))
            if dist < best_d:
                best_d, best_i = dist, i
        if best_i >= 0 and best_d <= tol:
            used.add(best_i); tp += 1
    return tp, len(dets) - tp, len(gts) - tp


def main():
    from models.single_view_final import SingleViewFinalModel

    m = SingleViewFinalModel()
    m.load("checkpoints/hawpv3-imagenet-03a84.pth", "checkpoints/mask2former")

    agg = {TC: [0, 0, 0], BC: [0, 0, 0]}
    for img_p in sorted((EXP / "data/real_rooms/room1").iterdir()):
        lbl = EXP / "data/labels/real_rooms" / f"real__{img_p.name}.json"
        if not lbl.exists():
            continue
        raw = cv2.imread(str(img_p))
        img, scale = downscale(raw)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt = json.loads(lbl.read_text())["corners"]
        out = m.predict_batch([rgb])[0]
        corners = out["structure"]["corners"]
        for typ in (TC, BC):
            dets = [c["pt"] for c in corners if c["type"] == typ]
            gts = [(g["px"] * scale, g["py"] * scale) for g in gt if g["type"] == typ]
            tp, fp, fn = match(dets, gts, TOL)
            for k, v in enumerate((tp, fp, fn)):
                agg[typ][k] += v
        print(f"{img_p.name}: TC={sum(1 for c in corners if c['type']==TC)} "
              f"BC={sum(1 for c in corners if c['type']==BC)}")

    tot = [0, 0, 0]
    for typ in (TC, BC):
        tp, fp, fn = agg[typ]
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        print(f"{typ}: P={p:.3f} R={r:.3f} F1={f1:.3f} ({tp}/{fp}/{fn})")
        for k in range(3):
            tot[k] += agg[typ][k]
    tp, fp, fn = tot
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    print(f"ALL: F1={2*p*r/max(p+r,1e-9):.3f}  (실험 기준 0.623)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: parity 실행 + 판정**

```bash
poetry run python scripts/eval_singleview_parity.py
```
Expected: 전체 F1 이 실험 기준(0.623)과 **±0.05 이내**. NCR 폴백 게이트 제거로 BC 가 소폭 다를 수 있다 — 편차가 이보다 크면 systematic-debugging 으로 원인 규명(흔한 원인: RGB/BGR 혼동, HAWP op 파라미터 누락, vote/weight 상수 오타). **임계값을 조정해서 맞추는 것 금지.**

- [ ] **Step 3: end-to-end analyze 스모크 (hybrid_consensus)**

```bash
LAYOUT_STRATEGY=mock REGISTRATION_STRATEGY=hybrid_consensus poetry run python - <<'EOF'
import asyncio, cv2, numpy as np
from pathlib import Path
from app.infrastructure.ai import HybridConsensusStrategy

async def main():
    s = HybridConsensusStrategy()
    await s.load_model("checkpoints/hawpv3-imagenet-03a84.pth")
    room = Path.home() / "cv-to-3d-reconstruction/data/real_rooms/room1"
    imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            for p in sorted(room.iterdir())[:3]]
    out = await s.register(imgs, [], [])
    print("vertices:", len(out["vertices"]), "edges:", len(out["edges"]),
          "views:", len(out["views"]), "meta:", out["meta"] is not None)

asyncio.run(main())
EOF
```
Expected: 예외 없이 vertices/edges/views/meta 출력, `nvidia-smi` 로 peak 가 8GB 이내 (스테이지 순차 실행 확인). OOM 발생 시 CLAUDE.md Known Issues 의 VGGT OOM 절차 참조 — 뷰 수 축소가 아니라 상주 모델 겹침을 의심할 것.

- [ ] **Step 4: 전체 게이트**

```bash
poetry run pytest -q && poetry run ruff check . && poetry run mypy app
```
Expected: 사전 실패 2개(mock 결정성) 외 전부 PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_singleview_parity.py
git commit -m "[feature] 단일뷰 이식 parity 검증 스크립트 — 실험 real 평가 재현"
```

---

### Task 13: CLAUDE.md 갱신 + 마무리

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: CLAUDE.md 갱신**

기존 스타일(모델 기능 절 + 핵심 교훈)에 맞춰:
- 모델 전략 선택 절: `LAYOUT_STRATEGY=single_view_final`, `REGISTRATION_STRATEGY=hybrid_consensus` 항목과 필요 가중치(linea/dav2/hawp/mask2former + GeoCalib torch-hub/NormalBae HF 자동) 추가.
- 신규 절 "단일뷰 최종 전략 (`models/single_view_final/`)": 운영점(A+C+D+L+E vote 0.60 psoft / BC A+G vote 0.30 vert_bc), 모듈 표, 스테이지 순차 로드 구조, LINEA subprocess 격리 이유(top-level `models` 충돌), NCR 미이식 및 add_gravity_bc near_wall 폴백 제거 주석, 실험 수치(real F1 0.623)와 parity 스크립트 경로.
- 신규 절 "hybrid_consensus 멀티뷰 (`models/hybrid_consensus/`)": 합의 원리(view-disjoint 클러스터, 확신 있는 부정만 제거, 후보 승격 transfer, 가려진 BC ray∩바닥평면), 실험 수치(S3D 0.405 / real 무해).
- Known Issues: geocalib 는 git 의존성(PyPI 없음), controlnet-aux(NormalBae) HF 자동 다운로드 필요.

- [ ] **Step 2: github_issue.md 정리**

`github_issue.md` 는 이슈 초안(미추적) — `.backups/` 에 사본 후 삭제하거나 유지 여부를 커밋에 포함하지 않는다 (git add 금지).

- [ ] **Step 3: 최종 게이트 + Commit**

```bash
poetry run pytest -q && poetry run ruff check . && poetry run mypy app
git add CLAUDE.md
git commit -m "[docs] 단일뷰 최종·hybrid_consensus 전략 이식 문서화"
git log --oneline main..HEAD
```

- [ ] **Step 4: 브랜치 push**

```bash
git push -u origin feature/11-port-best-singleview--multiview-strategies-to-ai-server
```
PR 은 **dev 브랜치 대상**, 본문에 AI 트레일러 금지. PR 생성은 사용자 확인 후.

---

## Self-Review 결과

- 이슈 체크리스트 커버리지: 가중치 확보(T1-2), FinalSingleViewStrategy+DI(T3-8), HybridConsensusStrategy+DI(T9-10), Mapper 확장(T11), 통합 테스트(T12), CLAUDE.md(T13) — 전부 매핑됨.
- 이슈의 "구현 위치 `app/infrastructure/ai/strategies/`" 표기는 현 코드베이스 관례(`app/infrastructure/ai/*_impl.py` + `strategies/` 는 mock 전용)와 다르다 — **관례를 따라 `*_impl.py` 에 배치** (기존 hawp/tcmax/vggt 구현과 일관).
- 이슈의 `checkpoints/geocalib_cvpr24.pt` 는 실제로는 torch hub 캐시 자동 로드 — 별도 파일 불필요 (T13 문서화).
