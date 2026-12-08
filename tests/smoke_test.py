"""End-to-end smoke test on synthetic data with a tiny random ViT (CPU, no downloads).

    python tests/smoke_test.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_raw(raw_img, raw_mask, n=6, size=96, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(raw_img, exist_ok=True)
    os.makedirs(raw_mask, exist_ok=True)
    for i in range(n):
        img = (rng.random((size, size, 3)) * 80).astype(np.uint8)
        yy, xx = np.mgrid[:size, :size]
        cy, cx, r = rng.integers(25, 70), rng.integers(25, 70), rng.integers(10, 22)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
        img[m] = [200, 60, 60]
        Image.fromarray(img).save(os.path.join(raw_img, f"im{i}.jpg"))
        Image.fromarray(m.astype(np.uint8) * 255).save(os.path.join(raw_mask, f"im{i}_mask.png"))


def run(cmd):
    print("+", " ".join(cmd))
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for cls in ("circleA", "circleB"):
            make_raw(f"{tmp}/raw/{cls}/img", f"{tmp}/raw/{cls}/mask", seed=hash(cls) % 100)
            run([sys.executable, "-m", "augvote.prepare_data", "generic",
                 "--img-dir", f"{tmp}/raw/{cls}/img", "--mask-dir", f"{tmp}/raw/{cls}/mask",
                 "--mask-suffix", "_mask", "--class-name", cls, "--out", f"{tmp}/data/toy"])
        for shots in (1, 3):
            run([sys.executable, "-m", "augvote.eval", "--data-root", f"{tmp}/data", "--dataset", "toy",
                 "--backbone", "tiny_random", "--shots", str(shots), "--episodes", "4",
                 "--img-size", "128", "--eval-size", "96", "--n-aug", "4", "--layers", "last4",
                 "--device", "cpu", "--out", f"{tmp}/results"])
        run([sys.executable, "-m", "augvote.analysis", f"{tmp}/results"])
        path = f"{tmp}/results/toy/tiny_random/3shot_seed0.jsonl"
        with open(path) as f:
            rec = json.loads(f.readline())
        assert len(rec["layer_iu"]) == 4 and rec["proxy_loo"][0] is not None
        assert any(k.startswith("soft_combo") for k in rec["fused"])
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
