"""Turn per-episode JSONL logs into tables.

    python -m augvote.analysis results/            # every run found under results/
    python -m augvote.analysis results/ --md out.md

Strategies reported (mIoU = mean over classes of accumulated I/U, HSNet/PATNet convention):
  last            last layer only (the usual baseline)
  L<k>            fixed layer k
  oracle          per-episode best layer using the query label (upper bound, not a method)
  mean            uniform average of all layers' score maps
  hard_<proxy>    pick the layer maximising a proxy (entropy: minimising)
  soft_<proxy>_T  softmax(proxy / T)-weighted score maps   <- AugVote = soft_aug / soft_combo
  gap%            share of the (oracle - last) gap recovered by the best AugVote variant
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np


def load(path: str) -> List[dict]:
    """Records of one run; a repeated episode index (two machines on one job) is counted once,
    and a truncated last line (write cut off by a disconnect) is ignored."""
    recs, seen = [], set()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            ep = r.get("episode")
            if ep is not None:
                if ep in seen:
                    continue
                seen.add(ep)
            recs.append(r)
    return recs


def best_tuning(root: str) -> dict:
    """Pick the tuning variant (tag '<aug>_<layers>') and temperature with the highest AugVote
    mIoU (soft_aug / soft_combo) over every tuning run under root."""
    best = None
    for path in find_runs(root):
        stem = os.path.basename(path)[:-len(".jsonl")]
        parts = stem.split("_", 2)  # 1shot, seed0, <aug>_<layers>
        if len(parts) < 3 or "_" not in parts[2]:
            continue
        aug, layers = parts[2].rsplit("_", 1)
        recs = load(path)
        if not recs:
            continue
        s = strategies(recs)
        for k, v in s.items():
            if k.startswith(("soft_aug_T", "soft_combo_T")) and (best is None or v > best["miou"]):
                best = {"aug": aug, "layers": layers, "strategy": k, "T": float(k.split("_T")[-1]),
                        "miou": round(v, 2), "last": round(s["last"], 2),
                        "oracle": round(s["oracle"], 2), "episodes": len(recs),
                        "run": os.path.relpath(path, root)}
    if best is None:
        raise SystemExit(f"no tuning runs named <k>shot_seed<s>_<aug>_<layers>.jsonl under {root}")
    # Differences below `tol` mIoU are noise at 300 episodes: among the variants that close to the
    # best, prefer fewer layers (cheaper), then the default augmentation (simplest).
    tol, cands = 0.5, []
    for path in find_runs(root):
        stem = os.path.basename(path)[:-len(".jsonl")]
        parts = stem.split("_", 2)
        if len(parts) < 3 or "_" not in parts[2]:
            continue
        aug, layers = parts[2].rsplit("_", 1)
        recs = load(path)
        if not recs:
            continue
        s = strategies(recs)
        for k, v in s.items():
            if k.startswith(("soft_aug_T", "soft_combo_T")) and v >= best["miou"] - tol:
                cands.append((s["_L"], aug != "default", -v, aug, layers, k, v, s, path))
    if cands:
        nL, _, _, aug, layers, k, v, s, path = min(cands)
        best = {"aug": aug, "layers": layers, "strategy": k, "T": float(k.split("_T")[-1]),
                "miou": round(v, 2), "best_any": best["miou"], "last": round(s["last"], 2),
                "oracle": round(s["oracle"], 2), "episodes": len(load(path)),
                "run": os.path.relpath(path, root), "rule": f"simplest variant within {tol} mIoU"}
    best["extra"] = f"--aug {best['aug']} --layers {best['layers']}"
    return best


def miou(records: List[dict], parts_fn) -> Dict[str, float]:
    acc = defaultdict(lambda: np.zeros(4))
    for r in records:
        acc[r["class"]] += np.asarray(parts_fn(r), dtype=float)
    ious = [a[0] / max(a[1], 1) for a in acc.values()]
    tot = sum(acc.values())
    fb = (tot[0] / max(tot[1], 1) + tot[2] / max(tot[3], 1)) / 2
    return {"miou": 100 * float(np.mean(ious)), "fbiou": 100 * fb}


def _ep_iou(p):
    return p[0] / p[1] if p[1] > 0 else 1.0


def strategies(records: List[dict]) -> Dict[str, float]:
    layers = records[0]["layers"]
    L = len(layers)
    out = {}
    out["last"] = miou(records, lambda r: r["layer_iu"][-1])["miou"]
    for i, l in enumerate(layers):
        out[f"L{l}"] = miou(records, lambda r, i=i: r["layer_iu"][i])["miou"]
    out["oracle"] = miou(records, lambda r: max(r["layer_iu"], key=_ep_iou))["miou"]

    def hard(key, lower=False):
        def f(r):
            v = r[key]
            if v is None or v[0] is None:
                return None
            i = int(np.argmin(v) if lower else np.argmax(v))
            return r["layer_iu"][i]
        if f(records[0]) is None:
            return None
        return miou(records, f)["miou"]

    for key, name, lower in [("proxy_aug", "hard_aug", False), ("proxy_loo", "hard_loo", False),
                             ("proxy_self", "hard_self", False), ("entropy", "hard_entropy", True)]:
        v = hard(key, lower)
        if v is not None:
            out[name] = v
    for k in records[0]["fused"]:
        out[k] = miou(records, lambda r, k=k: r["fused"][k])["miou"]

    augvote = [v for k, v in out.items() if k.startswith(("soft_aug", "soft_combo"))]
    gap = out["oracle"] - out["last"]
    if augvote and gap > 1e-6:
        out["gap%"] = 100 * (max(augvote) - out["last"]) / gap
    out["_L"] = L
    return out


def proxy_correlation(records: List[dict]) -> Dict[str, float]:
    """Mean per-episode Kendall tau between a proxy and the true per-layer query IoU."""
    from scipy.stats import kendalltau

    res = {}
    for key, sign in [("proxy_aug", 1), ("proxy_loo", 1), ("proxy_self", 1), ("entropy", -1)]:
        taus = []
        for r in records:
            v = r.get(key)
            if v is None or v[0] is None:
                break
            true = [_ep_iou(p) for p in r["layer_iu"]]
            if np.std(true) < 1e-9 or np.std(v) < 1e-9:
                continue
            t, _ = kendalltau(np.asarray(v) * sign, true)
            if not np.isnan(t):
                taus.append(t)
        if taus:
            res[key] = float(np.mean(taus))
    return res


def find_runs(root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--md", default=None, help="also write a markdown report here")
    ap.add_argument("--best-json", default=None,
                    help="tuning mode: write the best <aug>_<layers> variant and temperature here")
    args = ap.parse_args()
    if args.best_json:
        best = best_tuning(args.root)
        with open(args.best_json, "w") as f:
            json.dump(best, f, indent=1)
        print("best tuning config:", best)

    lines = []
    for path in find_runs(args.root):
        recs = load(path)
        if not recs:
            continue
        s = strategies(recs)
        c = proxy_correlation(recs)
        rel = os.path.relpath(path, args.root)
        lines.append(f"\n### {rel}  ({len(recs)} episodes, {s.pop('_L')} layers)\n")
        main_keys = ["last", "mean", "oracle", "hard_entropy", "hard_self", "hard_loo", "hard_aug"]
        soft = sorted(k for k in s if k.startswith("soft_"))
        keys = [k for k in main_keys if k in s] + soft + (["gap%"] if "gap%" in s else [])
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        lines.append("| " + " | ".join(f"{s[k]:.2f}" for k in keys) + " |")
        per_layer = {k: v for k, v in s.items() if k.startswith("L")}
        lines.append("\nper-layer mIoU: " + ", ".join(f"{k}={v:.1f}" for k, v in per_layer.items()))
        if c:
            lines.append("Kendall tau (proxy vs true layer IoU): "
                         + ", ".join(f"{k}={v:.3f}" for k, v in c.items()))
    text = "\n".join(lines) if lines else f"no *.jsonl runs under {args.root}"
    print(text)
    if args.md:
        with open(args.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
