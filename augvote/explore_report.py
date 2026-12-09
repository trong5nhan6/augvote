"""Summarise augvote.explore runs.

    python -m augvote.explore_report --root explore [--md explore/report.md]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

KEY = [  # (label, tag); {S} = main size, {L} = last layer
    ("OURS: support-validated config + flip", "ours"),
    ("OURS w/o flip", "ours_noflip"),
    ("last, +LayerNorm (old runs)", "r{S}_L{L}_norm"),
    ("last, pre-norm (FSSDINO)", "r{S}_L{L}"),
    ("+ flip TTA", "r{S}_L{L}_flip"),
    ("+ query proto", "r{S}_L{L}_qproto"),
    ("+ label prop.", "r{S}_L{L}_lp"),
    ("+ label prop. + query proto", "r{S}_L{L}_lp_qproto"),
    ("+ flip + label prop.", "r{S}_L{L}_flip_lp"),
    ("agg=max", "r{S}_L{L}_aggmax"),
    ("agg=max + query proto", "r{S}_L{L}_aggmax_qproto"),
    ("agg=max + label prop.", "r{S}_L{L}_aggmax_lp"),
    ("agg=max + lp + query proto", "r{S}_L{L}_aggmax_lp_qproto"),
    ("agg=max + flip + lp", "r{S}_L{L}_aggmax_flip_lp"),
    ("aug-shots", "r{S}_L{L}_augshots"),
    ("aug-shots + lp", "r{S}_L{L}_augshots_lp"),
    ("aug-shots + agg=max + lp", "r{S}_L{L}_augshots_aggmax_lp"),
    ("768 px", "r768_L{L}"),
    ("768 px + lp", "r768_L{L}_lp"),
    ("768 px + agg=max + lp", "r768_L{L}_aggmax_lp"),
]
CFG = {"mm_nolp": "r{S}_L{L}", "mm_lp": "r{S}_L{L}_lp", "max_nolp": "r{S}_L{L}_aggmax",
       "max_lp": "r{S}_L{L}_aggmax_lp"}


def miou(recs, get):
    acc = collections.defaultdict(lambda: np.zeros(2))
    for r in recs:
        v = get(r)
        if v is None:
            return float("nan")
        acc[r["class"]] += v
    return 100 * np.mean([a[0] / max(a[1], 1) for a in acc.values()])


def iou(p):
    return p[0] / max(p[1], 1)


def analyse(recs):
    tags = [t for t in recs[0]["iu"] if t.startswith("r")]
    S = min(int(t.split("_")[0][1:]) for t in tags)
    L = max(int(t.split("_")[1][1:]) for t in tags if t.startswith(f"r{S}_L"))
    f = lambda t: t.format(S=S, L=L)
    out = collections.OrderedDict()
    for lab, t in KEY:
        out[lab] = miou(recs, lambda r, t=f(t): r["iu"].get(t))
    layers = [f"r{S}_L{l}" for l in range(1, L + 1)]
    out["best fixed layer"] = max(miou(recs, lambda r, t=t: r["iu"][t]) for t in layers)
    out["oracle layer (all)"] = miou(recs, lambda r: max((r["iu"][t] for t in layers), key=iou))
    out["oracle layer (last 6)"] = miou(recs, lambda r: max((r["iu"][t] for t in layers[-6:]), key=iou))
    if "layer_proxy" in recs[0]:  # old AugVote idea: pick the layer by augmented-support IoU
        out["AugVote layer selection (last 6)"] = miou(
            recs, lambda r: r["iu"][f"r{S}_L{max(r['layer_proxy'], key=r['layer_proxy'].get)}"])
    if "proxy" in recs[0]:
        cfg = {k: f(v) for k, v in CFG.items()}
        out["config: per-episode proxy"] = miou(
            recs, lambda r: r["iu"][cfg[max(r["proxy"], key=r["proxy"].get)]])
        mean_p = {k: np.mean([r["proxy"][k] for r in recs]) for k in cfg}
        best = max(mean_p, key=mean_p.get)
        out["config: dataset proxy"] = miou(recs, lambda r: r["iu"][cfg[best]])
        out["_chosen"] = best
        cnt = collections.Counter(r.get("choice") for r in recs)
        out["_choices"] = " ".join(f"{k}:{100 * v / len(recs):.0f}%" for k, v in cnt.most_common())
        out["config: oracle of 4"] = miou(recs, lambda r: max((r["iu"][cfg[k]] for k in cfg), key=iou))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="explore")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    runs = {}
    for p in sorted(glob.glob(os.path.join(args.root, "*.jsonl"))):
        recs = [json.loads(l) for l in open(p) if l.strip()]
        if recs:
            runs[os.path.basename(p)[:-6]] = analyse(recs) | {"episodes": len(recs)}
    if not runs:
        raise SystemExit(f"no runs under {args.root}")
    names = list(runs)
    rows = [k for k in next(iter(runs.values())).keys() if not k.startswith("_")]
    lines = ["| variant | " + " | ".join(n.replace("_dinov3_vitb16", "").replace("_seed0", "") for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for row in rows:
        cells = []
        for n in names:
            v = runs[n].get(row, float("nan"))
            cells.append(f"{v:.0f}" if row == "episodes" else f"{v:.1f}")
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("dataset-proxy choice: " + ", ".join(f"{n}={runs[n].get('_chosen', '-')}" for n in names))
    lines.append("")
    lines.append("per-episode choices of OURS:")
    lines += [f"- {n}: {runs[n].get('_choices', '-')}" for n in names]
    txt = "\n".join(lines)
    print(txt)
    if args.md:
        with open(args.md, "w") as fo:
            fo.write(txt + "\n")


if __name__ == "__main__":
    main()
