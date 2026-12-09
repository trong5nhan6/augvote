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
from .augvote import EpisodeSet, build_augment, run_episode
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
    ap.add_argument("--norm", action="store_true",
                    help="apply the final LayerNorm to every layer (old default; pre-norm features, as in FSSDINO, are 3-9 mIoU better)")
    ap.add_argument("--chunk", type=int, default=32, help="max images per backbone forward")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers (image decoding)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="suffix for the output file (ablations)")
    return ap.parse_args()


def main():
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ds =FSSDataset(os.path.join(args.data_root, args.dataset))
    print(ds)
    ep_path = os.path.join(args.out, "_episodes", f"{args.dataset}_{args.shots}shot_seed{args.seed}.json")
    episodes = load_or_make_episodes(ds, ep_path, args.episodes, args.shots, args.seed)

    backbone = MultiLayerBackbone(args.backbone, args.device, fp16=not args.no_fp16,
                                  apply_norm=args.norm)
    layers = backbone.parse_layers(args.layers)
    img_size = backbone.image_size(args.img_size)
    print(f"backbone={args.backbone} source={backbone.source} dtype={backbone.dtype} patch={backbone.patch} regs={backbone.n_reg} "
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
        # keep complete records only: a disconnect can leave a half-written last line
        with open(out_path) as f:
            lines = [line for line in f if line.strip()]
        good = []
        for line in lines:
            try:
                json.loads(line)
                good.append(line.rstrip("\n") + "\n")
            except ValueError:
                break
        if len(good) != len(lines):
            with open(out_path, "w") as f:
                f.writelines(good)
            print(f"dropped {len(lines) - len(good)} incomplete line(s) from {out_path}")
        done = len(good)
    if done:
        print(f"resuming: {done} episodes already logged")

    loader = torch.utils.data.DataLoader(
        EpisodeSet(ds, episodes, done, img_size, args.eval_size), batch_size=None, shuffle=False,
        num_workers=args.workers, pin_memory=backbone.device.type == "cuda",
        prefetch_factor=4 if args.workers > 0 else None)
    cuda = backbone.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0, n_new = time.time(), 0
    with open(out_path, "a") as f:
        for sample in tqdm(loader, initial=done, total=len(episodes)):
            i = int(sample["index"])
            rec = run_episode(backbone, method, sample, layers, img_size, args.eval_size,
                              args.n_aug, aug, temps, seed=args.seed * 1_000_003 + i,
                              exclude_source=not args.no_exclude_source, chunk=args.chunk)
            rec["episode"] = i
            f.write(json.dumps(rec) + "\n")
            n_new += 1
            if i % 50 == 0:
                f.flush()
    dt = time.time() - t0
    if n_new == 0:
        print(f"nothing to do: {out_path} already holds {done} episodes")
    stats = {"episodes": n_new, "seconds": round(dt, 1),
             "s_per_episode": round(dt / max(n_new, 1), 4),
             "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
             "gpu": torch.cuda.get_device_name() if cuda else "cpu", "dtype": str(backbone.dtype), "source": backbone.source}
    if n_new:  # keep the timing of the run that did the work
        with open(os.path.join(out_dir, stem + ".timing.json"), "w") as tf:
            json.dump(stats, tf, indent=1)
    print(f"done -> {out_path}  {stats}")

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
