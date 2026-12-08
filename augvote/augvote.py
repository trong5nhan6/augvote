"""AugVote: augmentation-validated layer ensembling for training-free few-shot segmentation.

Idea: we cannot measure on the query which backbone layer segments best (no query label), but
we can build pseudo support->query pairs from the support itself. We augment the support image
and its mask (crop/flip/rotate/colour/blur) to imitate the support-query shift, run the base
matcher per layer and measure IoU against the augmented mask. Layers that transfer well under
this shift get larger weights; their class-score maps are averaged (soft ensembling) instead of
picking a single layer.

`run_episode` computes everything for one episode in a single pass:
  * the true IoU of every layer (oracle / fixed-layer baselines are derived offline),
  * several layer-quality proxies (aug, self-prediction, leave-one-out, entropy),
  * fused predictions for uniform averaging and softmax(proxy / T) for each temperature.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torchvision import tv_tensors
from torchvision.transforms import v2

from .data import FSSDataset, lowres_mask, mask_tensor, normalize, to_uint8_tensor
from .method import ProtoGram


# ---------------------------------------------------------------- augmentation
def build_augment(size: int, strength: str = "default") -> v2.Compose:
    if strength == "weak":
        return v2.Compose([
            v2.RandomResizedCrop(size, scale=(0.7, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.5),
        ])
    if strength == "geometric":
        return v2.Compose([
            v2.RandomResizedCrop(size, scale=(0.4, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomApply([v2.RandomRotation(20)], p=0.5),
        ])
    if strength == "photometric":
        return v2.Compose([
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.1),
            v2.RandomApply([v2.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.5),
        ])
    return v2.Compose([  # default = geometric + photometric
        v2.RandomResizedCrop(size, scale=(0.4, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.RandomRotation(20)], p=0.5),
        v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        v2.RandomGrayscale(p=0.1),
        v2.RandomApply([v2.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.5),
    ])


def augment_pairs(imgs: torch.Tensor, masks: torch.Tensor, n_aug: int, aug: v2.Compose,
                  max_tries: int = 10):
    """imgs (K,3,S,S) uint8, masks (K,S,S) bool -> aug imgs (M,3,S,S), masks (M,S,S), sources."""
    out_i, out_m, src = [], [], []
    K = imgs.shape[0]
    for j in range(n_aug):
        k = j % K
        need = max(16, int(0.1 * masks[k].sum()))
        for _ in range(max_tries):
            ai, am = aug(tv_tensors.Image(imgs[k]), tv_tensors.Mask(masks[k][None].to(torch.uint8)))
            if am.sum() >= need:
                break
        else:  # object kept falling out of the crop: plain horizontal flip
            ai, am = imgs[k].flip(-1), masks[k][None].flip(-1).to(torch.uint8)
        out_i.append(torch.as_tensor(ai))
        out_m.append(torch.as_tensor(am)[0] > 0)
        src.append(k)
    return torch.stack(out_i), torch.stack(out_m), src


# ---------------------------------------------------------------- metrics
def iou_parts(pred: torch.Tensor, gt: torch.Tensor) -> List[float]:
    """Return [I_fg, U_fg, I_bg, U_bg] for boolean tensors of equal shape."""
    i_fg = (pred & gt).sum().item()
    u_fg = (pred | gt).sum().item()
    i_bg = (~pred & ~gt).sum().item()
    u_bg = (~pred | ~gt).sum().item()
    return [i_fg, u_fg, i_bg, u_bg]


def fg_iou(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-image foreground IoU for (N,H,W) boolean tensors (empty union -> 1)."""
    inter = (pred & gt).flatten(1).sum(1).float()
    union = (pred | gt).flatten(1).sum(1).float()
    return torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))


def predict(scores: torch.Tensor, size: int) -> torch.Tensor:
    """(N,2,h,w) scores -> (N,size,size) boolean foreground prediction."""
    up = F.interpolate(scores, size=(size, size), mode="bilinear", align_corners=False)
    return up[:, 1] > up[:, 0]


# ---------------------------------------------------------------- episode
def load_episode(ds: FSSDataset, ep: dict, img_size: int, eval_size: int) -> Dict:
    """CPU part of an episode (file decode + resize). Runs inside DataLoader workers."""
    pairs = ds.items[ep["class"]]
    sup = [ds.load(pairs[i]) for i in ep["supports"]]
    q_img, q_mask = ds.load(pairs[ep["query"]])
    return {
        "s_u8": torch.stack([to_uint8_tensor(im, img_size) for im, _ in sup]),
        "s_m": torch.stack([mask_tensor(m, img_size) for _, m in sup]),
        "q_u8": to_uint8_tensor(q_img, img_size)[None],
        "q_gt": mask_tensor(q_mask, eval_size),
        "class": ep["class"],
    }


class EpisodeSet(torch.utils.data.Dataset):
    def __init__(self, ds: FSSDataset, episodes: List[dict], start: int, img_size: int,
                 eval_size: int):
        self.ds, self.eps, self.start = ds, episodes, start
        self.img_size, self.eval_size = img_size, eval_size

    def __len__(self):
        return len(self.eps) - self.start

    def __getitem__(self, i):
        out = load_episode(self.ds, self.eps[self.start + i], self.img_size, self.eval_size)
        out["index"] = self.start + i
        return out


@torch.no_grad()
def run_episode(backbone, method: ProtoGram, sample: Dict, layers: Sequence[int],
                img_size: int, eval_size: int, n_aug: int, aug: v2.Compose,
                temps: Sequence[float], seed: int, exclude_source: bool = True,
                chunk: Optional[int] = None) -> Dict:
    """GPU part of an episode. `sample` comes from load_episode (CPU tensors)."""
    dev = backbone.device
    torch.manual_seed(seed)  # torchvision v2 augmentations draw parameters from the global RNG

    s_u8 = sample["s_u8"].to(dev, non_blocking=True)
    s_m = sample["s_m"].to(dev, non_blocking=True)
    q_u8 = sample["q_u8"].to(dev, non_blocking=True)
    q_gt = sample["q_gt"].to(dev, non_blocking=True)
    K = s_u8.shape[0]
    ep = {"class": sample["class"]}

    a_u8, a_m, a_src = augment_pairs(s_u8, s_m, n_aug, aug) if n_aug > 0 else (None, None, [])
    batch = torch.cat([s_u8, q_u8] + ([a_u8] if n_aug > 0 else []))
    feats = backbone(normalize(batch), list(layers), chunk=chunk)

    h, w = next(iter(feats.values())).shape[-2:]
    s_low = lowres_mask(s_m, h, w)
    a_src_t = torch.tensor(a_src, device=dev)

    rec = {"class": ep["class"], "layers": list(layers), "layer_iu": [], "proxy_aug": [],
           "proxy_self": [], "proxy_loo": [], "entropy": []}
    q_scores = []
    for l in layers:
        f = feats[l]
        fs, fq = f[:K], f[K:K + 1]
        fa = f[K + 1:] if n_aug > 0 else None
        # k-means seeded per (episode, layer): a layer's prediction must not depend on which
        # other layers were evaluated before it (otherwise "last" changes with --layers)
        gen = torch.Generator().manual_seed(seed * 1009 + l)
        full = method.fit(fs, s_low, gen)

        # query prediction with this layer
        sq = method.score(full, fq)
        q_scores.append(sq[0])
        rec["layer_iu"].append(iou_parts(predict(sq, eval_size)[0], q_gt))

        # entropy of the query prediction (lower = more confident)
        p = sq[0, 1] / (sq[0, 0] + sq[0, 1]).clamp_min(1e-8)
        ent = -(p * p.clamp_min(1e-8).log() + (1 - p) * (1 - p).clamp_min(1e-8).log())
        rec["entropy"].append(ent.mean().item())

        # self-prediction: re-segment the supports with their own prototypes
        rec["proxy_self"].append(fg_iou(predict(method.score(full, fs), img_size), s_m).mean().item())

        # leave-one-out models (only meaningful when K > 1)
        loo = [method.fit(fs[[j for j in range(K) if j != k]], s_low[[j for j in range(K) if j != k]], gen)
               for k in range(K)] if K > 1 else []
        if loo:
            ious = [fg_iou(predict(method.score(loo[k], fs[k:k + 1]), img_size), s_m[k:k + 1])
                    for k in range(K)]
            rec["proxy_loo"].append(torch.cat(ious).mean().item())
        else:
            rec["proxy_loo"].append(None)

        # augmentation proxy
        if n_aug > 0:
            if loo and exclude_source:
                a_iou = torch.empty(n_aug, device=dev)
                for k in range(K):
                    sel = a_src_t == k
                    if sel.any():
                        a_iou[sel] = fg_iou(predict(method.score(loo[k], fa[sel]), img_size), a_m[sel])
            else:
                a_iou = fg_iou(predict(method.score(full, fa), img_size), a_m)
            rec["proxy_aug"].append(a_iou.mean().item())
        else:
            rec["proxy_aug"].append(None)

    # ---- fused predictions
    qs = torch.stack(q_scores)  # (L,2,h,w)
    fused = {"mean": iou_parts(predict(qs.mean(0, keepdim=True), eval_size)[0], q_gt)}
    proxies = {}
    if n_aug > 0:
        proxies["aug"] = torch.tensor(rec["proxy_aug"], device=dev)
    if K > 1:
        proxies["loo"] = torch.tensor(rec["proxy_loo"], device=dev)
        if n_aug > 0:
            proxies["combo"] = (proxies["aug"] + proxies["loo"]) / 2
    proxies["self"] = torch.tensor(rec["proxy_self"], device=dev)
    for name, s in proxies.items():
        for T in temps:
            wts = torch.softmax(s / T, 0)
            fs_ = (wts[:, None, None, None] * qs).sum(0, keepdim=True)
            fused[f"soft_{name}_T{T:g}"] = iou_parts(predict(fs_, eval_size)[0], q_gt)
    rec["fused"] = fused
    return rec
