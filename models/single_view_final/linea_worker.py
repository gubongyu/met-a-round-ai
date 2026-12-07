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
    ap.add_argument("--cpu", action="store_true", help="CPU 강제")
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    device = torch.device("cpu" if args.cpu else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    model, postprocessor = build_model(args.weights, device)

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.post = postprocessor

        def forward(self, images, orig_size):
            out = self.model(images)
            return self.post(out, orig_size)

    net = Wrapped().to(device).eval()
    for job in jobs:
        im = Image.open(job["image"]).convert("RGB")
        w, h = im.size
        with torch.no_grad():
            lines, scores = net(_TF(im).unsqueeze(0).to(device),
                                torch.tensor([[w, h]]).to(device))
        np.savez_compressed(job["out"],
                            lines=lines[0].cpu().numpy().astype(np.float32),
                            scores=scores[0].cpu().numpy().astype(np.float32))
        print(f"[linea] {job['image']} -> {job['out']} "
              f"({(scores[0] > 0.5).sum().item()} lines>0.5)", flush=True)
    if device.type == "cuda":
        print(f"[linea] vram MB: {round(torch.cuda.max_memory_allocated() / 1e6)}")


if __name__ == "__main__":
    main()
