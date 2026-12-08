"""Run one (dataset, backbone, shots, seed) configuration and log every episode.

    python -m augvote.eval --data-root data --dataset isic --backbone dinov3_vitb16 \
        --shots 1 --episodes 1000 --seed 0 --out results

Output: <out>/<dataset>/<backbone>/<shots>shot_seed<seed>.jsonl (one JSON record per episode).
Runs resume automatically: episodes already in the file are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from tqdm import tqdm

from .analysis import proxy_correlation, strategies
from .augvote import build_augment, run_episode
from .backbones import MultiLayerBackbone
from .data import FSSDataset, load_or_make_episodes
from .method import ProtoGram


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dataset", required=True, help="folder name under --data-root")
    ap.add_argument("--backbone", default="dinov3_vitb16")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default="last6", help="'last6', 'all' or '7,9,12'")
    ap.add_argument("--img-size", type=int, default=512, help="rounded to a multiple of the patch")
    ap.add_argument("--eval-size", type=int, default=400, help="PATNet evaluates at 400x400")
    ap.add_argument("--n-aug", type=int, default=8)
    ap.add_argument("--aug", default="default",
                    choices=["default", "weak", "geometric", "photometric"])
    ap.add_argument("--temps", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--no-exclude-source", action="store_true",
                    help="K>1: also use the augmented image's own source as support")
    ap.add_argument("--n-protos", type=int, default=5)
    ap.add_argument("--no-gram", action="store_true")
    ap.add_argument("--no-norm", action="store_true",
                    help="do not apply the final LayerNorm to intermediate layers")
    ap.add_argument("--chunk", type=int, default=16, help="backbone batch size")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="suffix for the output file (ablations)")
    return ap.parse_args()


def main():
    args = parse_args()
    ds = FSSDataset(os.path.join(args.data_root, args.dataset))
    print(ds)
    ep_path = os.path.join(args.out, "_episodes", f"{args.dataset}_{args.shots}shot_seed{args.seed}.json")
    episodes = load_or_make_episodes(ds, ep_path, args.episodes, args.shots, args.seed)

    backbone = MultiLayerBackbone(args.backbone, args.device, fp16=not args.no_fp16,
                                  apply_norm=not args.no_norm)
    layers = backbone.parse_layers(args.layers)
    img_size = backbone.image_size(args.img_size)
    print(f"backbone={args.backbone} patch={backbone.patch} regs={backbone.n_reg} "
          f"layers={layers} img={img_size}")

    method = ProtoGram(n_protos=args.n_protos, use_gram=not args.no_gram)
    aug = build_augment(img_size, args.aug)
    temps = [float(t) for t in args.temps.split(",") if t]

    out_dir = os.path.join(args.out, args.dataset, args.backbone)
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{args.shots}shot_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out_path = os.path.join(out_dir, stem + ".jsonl")
    with open(os.path.join(out_dir, stem + ".config.json"), "w") as f:
        json.dump(vars(args) | {"layers_resolved": layers, "img_size_resolved": img_size}, f, indent=1)

    done = 0
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = sum(1 for line in f if line.strip())
    if done:
        print(f"resuming: {done} episodes already logged")

    t0 = time.time()
    with open(out_path, "a") as f:
        for i in tqdm(range(done, len(episodes)), initial=done, total=len(episodes)):
            rec = run_episode(backbone, method, ds, episodes[i], layers, img_size, args.eval_size,
                              args.n_aug, aug, temps, seed=args.seed * 1_000_003 + i,
                              exclude_source=not args.no_exclude_source, chunk=args.chunk)
            rec["episode"] = i
            f.write(json.dumps(rec) + "\n")
            if i % 50 == 0:
                f.flush()
    print(f"done in {time.time() - t0:.0f}s -> {out_path}")

    with open(out_path) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    s = strategies(recs)
    s.pop("_L", None)
    keys = ["last", "mean", "oracle"] + sorted(k for k in s if k.startswith(("hard_", "soft_"))) \
        + (["gap%"] if "gap%" in s else [])
    for k in keys:
        print(f"  {k:28s} {s[k]:6.2f}")
    print("  kendall tau:", {k: round(v, 3) for k, v in proxy_correlation(recs).items()})


if __name__ == "__main__":
    main()
