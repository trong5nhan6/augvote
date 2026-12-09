"""Exploration run: which training-free components actually help on top of a faithful
FSSDINO read-out (frozen DINOv3, last layer)?  One JSON record per episode with the IoU parts
of every variant, so any combination / selection rule can be evaluated offline.

    python -m augvote.explore --data-root data --dataset isic --shots 1 --episodes 600 \
        --out explore

Variants (tags):
  r512_L{1..12}           pre-norm features of every block (FSSDINO uses pre-norm hidden states)
  r512_L12_norm           final LayerNorm applied (what the main AugVote runs used)
  *_aggmax                class score = max over prototype/Gram maps (instead of max*mean)
  *_lp                    seeded label propagation on the query's own kNN patch graph
  *_lp_qproto             + one query prototype per class from confident propagated labels
  *_flip                  horizontal-flip test-time augmentation of the query
  *_augshots              augmented support views used as extra support shots
  r768_*                  input 768 px instead of 512
Per episode also "proxy": IoU of each {mm,max} x {nolp,lp} pipeline on augmented supports
(pseudo-queries with known masks), for label-free per-episode/per-dataset configuration choice.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .augvote import augment_pairs, build_augment
from .backbones import MultiLayerBackbone
from .data import FSSDataset, load_or_make_episodes, lowres_mask, mask_tensor, normalize, to_uint8_tensor
from .method import spherical_kmeans


def models_of(fs, idx_sets, gen, k=5):
    out = []
    for idx in idx_sets:
        fn = F.normalize(fs[idx], dim=1)
        out.append([spherical_kmeans(fn, k, 10, gen), fn.T @ fn / fn.shape[0]])
    return out


def score(models, q, agg="mm"):
    """q (d,P) -> (2,P) class scores (FSSDINO read-out: prototype cosines + Gram map)."""
    qn = F.normalize(q, dim=0)
    res = []
    for protos, gram in models:
        maps = (protos @ qn).clamp_min(0)
        g = (qn * (gram @ qn)).sum(0)
        g = (g - g.min()) / (g.max() - g.min()).clamp_min(1e-8)
        maps = torch.cat([maps, g[None]], 0)
        res.append(maps.mean(0) * maps.amax(0) if agg == "mm" else maps.amax(0))
    return torch.stack(res)


def graph(q, knn=20):
    """kNN graph on query patches: Gaussian kernel of cosine distance, self-tuning bandwidth,
    symmetric normalisation."""
    qn = F.normalize(q, dim=0)
    d2 = (2 - 2 * (qn.T @ qn)).clamp_min(0)
    d2.fill_diagonal_(float("inf"))
    v, i = d2.topk(knn, dim=1, largest=False)
    sig = v[:, -1].clamp_min(1e-6).sqrt()
    w = torch.exp(-v / (sig[:, None] * sig[i]))
    W = torch.zeros_like(d2).scatter_(1, i, w)
    W = torch.maximum(W, W.T)
    dg = W.sum(1).clamp_min(1e-8).rsqrt()
    return dg[:, None] * W * dg[None]


def propagate(sc, S, alpha=0.9, steps=30, beta=2.0):
    z = (sc - sc.mean()) / sc.std().clamp_min(1e-6)
    y0 = torch.softmax(beta * z, 0)
    y = y0.clone()
    for _ in range(steps):
        y = alpha * (y @ S.T) + (1 - alpha) * y0
    return y


def add_query_protos(m, y, fq, top=0.9):
    pred = y.argmax(0)
    mq = [[mm[0].clone(), mm[1]] for mm in m]
    for c in range(2):
        sel = pred == c
        if sel.sum() >= 5:
            thr = torch.quantile(y[c][sel], top)
            idx = sel & (y[c] >= thr)
            mq[c][0] = torch.cat([mq[c][0], F.normalize(fq[:, idx].mean(1), dim=0)[None]])
    return mq


def aug_iou(sc, gt, hw):
    up = F.interpolate(sc.reshape(1, 2, *hw), size=gt.shape[-2:], mode="bilinear", align_corners=False)[0]
    pr = up[1] > up[0]
    return (pr & gt).sum().item() / max((pr | gt).sum().item(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="dinov3_vitb16")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-aug", type=int, default=4)
    ap.add_argument("--sizes", default="512,768")
    ap.add_argument("--eval-size", type=int, default=400)
    ap.add_argument("--out", default="explore")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    bb = MultiLayerBackbone(args.backbone, device=args.device, apply_norm=False)
    ds = FSSDataset(os.path.join(args.data_root, args.dataset))
    ep_path = os.path.join(args.out, "_episodes", f"{args.dataset}_{args.shots}shot_seed{args.seed}.json")
    eps = load_or_make_episodes(ds, ep_path, args.episodes, args.shots, args.seed)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{args.dataset}_{bb.name}_{args.shots}shot_seed{args.seed}.jsonl")
    done = 0
    if os.path.exists(out_path):
        good = []
        for line in open(out_path):
            try:
                json.loads(line)
                good.append(line.rstrip("\n") + "\n")
            except json.JSONDecodeError:
                break
        with open(out_path, "w") as f:
            f.writelines(good)
        done = len(good)
    print(f"{args.dataset} {args.shots}-shot: {done}/{len(eps)} done, source={bb.source}", flush=True)
    sizes = [bb.image_size(int(s)) for s in args.sizes.split(",")]
    E = args.eval_size
    L = bb.num_layers

    def parts(sc, hw, gt):
        up = F.interpolate(sc.reshape(1, 2, *hw), size=gt.shape, mode="bilinear", align_corners=False)[0]
        pred = up[1] > up[0]
        return [(pred & gt).sum().item(), (pred | gt).sum().item()]

    t0 = time.time()
    with open(out_path, "a") as fout:
        for ei in range(done, len(eps)):
            ep = eps[ei]
            torch.manual_seed(args.seed * 100003 + ei)
            pairs = ds.items[ep["class"]]
            sup = [ds.load(pairs[i]) for i in ep["supports"]]
            qi, qm = ds.load(pairs[ep["query"]])
            q_gt = mask_tensor(qm, E).to(dev)
            K = len(sup)
            r = {"episode": ei, "class": ep["class"], "iu": {}}
            gen = lambda l: torch.Generator().manual_seed(args.seed * 1000003 + ei * 1009 + l)
            for si, IMG in enumerate(sizes):
                main_size = si == 0
                layers = list(range(1, L + 1)) if main_size else [L]
                s_u8 = torch.stack([to_uint8_tensor(im, IMG) for im, _ in sup])
                s_m = torch.stack([mask_tensor(m, IMG) for _, m in sup])
                q_u8 = to_uint8_tensor(qi, IMG)[None]
                n_aug = args.n_aug if main_size else 0
                batch = [s_u8, q_u8, q_u8.flip(-1)]
                if n_aug:
                    a_u8, a_m, a_src = augment_pairs(s_u8, s_m, n_aug, build_augment(IMG, "default"))
                    batch.append(a_u8)
                    a_m = a_m.to(dev)
                fe = bb(normalize(torch.cat(batch)).to(dev), layers)
                h, w = fe[layers[-1]].shape[-2:]

                def masks_of(m):
                    sl = lowres_mask(m.float().to(dev) > 0.5, h, w).reshape(-1)
                    fg = sl >= 0.5
                    if fg.sum() == 0:
                        fg = sl >= sl.max().clamp_min(1e-6)
                    return ~fg, fg

                bg, fg = masks_of(s_m)
                for l in layers:
                    f = fe[l]
                    d = f.shape[1]
                    fs = f[:K].permute(0, 2, 3, 1).reshape(-1, d)
                    fq = f[K].reshape(d, -1)
                    m = models_of(fs, [bg, fg], gen(l))
                    tag = f"r{IMG}_L{l}"
                    sc = score(m, fq)
                    r["iu"][tag] = parts(sc, (h, w), q_gt)
                    if n_aug and l > L - 6:
                        # model used to segment augmented view j: leave its source support out
                        # (K > 1), otherwise the full 1-shot model
                        P = h * w
                        if K > 1:
                            loo = []
                            for k in range(K):
                                keep = torch.ones(K * P, dtype=torch.bool, device=fs.device)
                                keep[k * P:(k + 1) * P] = False
                                loo.append(models_of(fs[keep], [bg[keep], fg[keep]], gen(l)))
                            m_for = [loo[a_src[j]] for j in range(n_aug)]
                        else:
                            m_for = [m] * n_aug
                        r.setdefault("layer_proxy", {})[str(l)] = float(np.mean(
                            [aug_iou(score(m_for[j], f[K + 2 + j].reshape(d, -1)), a_m[j], (h, w))
                             for j in range(n_aug)]))
                    if l != L:
                        continue
                    if main_size and bb.norm is not None:  # what the AugVote main runs used
                        fnm = bb.norm(f.permute(0, 2, 3, 1).to(bb.dtype)).float().permute(0, 3, 1, 2)
                        fsn = fnm[:K].permute(0, 2, 3, 1).reshape(-1, d)
                        r["iu"][tag + "_norm"] = parts(score(models_of(fsn, [bg, fg], gen(l)), fnm[K].reshape(d, -1)), (h, w), q_gt)
                    fqf = f[K + 1].reshape(d, -1)
                    S = graph(fq)
                    for agg in ("mm", "max"):
                        nm = "" if agg == "mm" else "_aggmax"
                        s0 = sc if agg == "mm" else score(m, fq, "max")
                        if agg == "max":
                            r["iu"][tag + nm] = parts(s0, (h, w), q_gt)
                        sflip = 0.5 * (s0 + score(m, fqf, agg).reshape(2, h, w).flip(-1).reshape(2, -1))
                        r["iu"][tag + nm + "_flip"] = parts(sflip, (h, w), q_gt)
                        # query prototypes from the plain prediction (no propagation)
                        p0 = s0 / s0.sum(0, keepdim=True).clamp_min(1e-8)
                        r["iu"][tag + nm + "_qproto"] = parts(
                            score(add_query_protos(m, p0, fq), fq, agg), (h, w), q_gt)
                        y = propagate(s0, S)
                        r["iu"][tag + nm + "_lp"] = parts(y, (h, w), q_gt)
                        r["iu"][tag + nm + "_flip_lp"] = parts(propagate(sflip, S), (h, w), q_gt)
                        y2 = propagate(score(add_query_protos(m, y, fq), fq, agg), S)
                        r["iu"][tag + nm + "_lp_qproto"] = parts(y2, (h, w), q_gt)
                    if n_aug:
                        prox = collections.defaultdict(list)
                        for j in range(n_aug):
                            fqa = f[K + 2 + j].reshape(d, -1)
                            Sa = graph(fqa)
                            for agg in ("mm", "max"):
                                s_a = score(m_for[j], fqa, agg)
                                for lp in (False, True):
                                    sa = propagate(s_a, Sa) if lp else s_a
                                    prox[f"{agg}_{'lp' if lp else 'nolp'}"].append(aug_iou(sa, a_m[j], (h, w)))
                        r["proxy"] = {k: float(np.mean(v)) for k, v in prox.items()}
                        # OURS: the configuration with the best augmented-support IoU, + flip TTA
                        best = max(r["proxy"], key=r["proxy"].get)
                        agg_b, lp_b = best.split("_")
                        base = tag + ("_aggmax" if agg_b == "max" else "")
                        r["choice"] = best
                        r["iu"]["ours_noflip"] = r["iu"][base + ("_lp" if lp_b == "lp" else "")]
                        r["iu"]["ours"] = r["iu"][base + ("_flip_lp" if lp_b == "lp" else "_flip")]
                        fa = f[K + 2:].permute(0, 2, 3, 1).reshape(-1, d)
                        abg, afg = masks_of(a_m)
                        m2 = models_of(torch.cat([fs, fa]), [torch.cat([bg, abg]), torch.cat([fg, afg])], gen(l))
                        for agg in ("mm", "max"):
                            nm = "" if agg == "mm" else "_aggmax"
                            s2 = score(m2, fq, agg)
                            r["iu"][tag + "_augshots" + nm] = parts(s2, (h, w), q_gt)
                            r["iu"][tag + "_augshots" + nm + "_lp"] = parts(propagate(s2, S), (h, w), q_gt)
            fout.write(json.dumps(r) + "\n")
            fout.flush()
            if (ei + 1) % 50 == 0:
                print(f"  {args.dataset} {args.shots}-shot {ei+1}/{len(eps)} {time.time()-t0:.0f}s", flush=True)
    print(f"{args.dataset} {args.shots}-shot finished", flush=True)


if __name__ == "__main__":
    main()
