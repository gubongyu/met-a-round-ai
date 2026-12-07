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
