"""Training-free prototype + Gram matcher on frozen features (FSSDINO-style re-implementation).

For each class (background, foreground):
  * spherical k-means on the support features -> n prototypes
  * cosine map between every query patch and every prototype (clamped at 0)
  * Gram (second-order) map  q^T G q,  G = mean(f f^T) over the class's support features,
    min-max normalised to [0, 1] per image
  * class score = mean(maps) * max(maps)
Prediction = argmax over {background, foreground}.

This follows the description in Zakir & Ho (arXiv 2602.07550). Check it against the official
code (github.com/hussni0997/fssdino) before reporting numbers as "FSSDINO".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F


def spherical_kmeans(x: torch.Tensor, k: int, iters: int = 10,
                     gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """x: (N,d) L2-normalised. Returns (k',d) normalised centroids, k' = min(k, N)."""
    N = x.shape[0]
    k = max(1, min(k, N))
    init = torch.randperm(N, generator=gen)[:k].to(x.device)
    c = x[init].clone()
    for _ in range(iters):
        assign = (x @ c.T).argmax(1)
        new = torch.zeros_like(c).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        empty = counts == 0
        new[empty] = c[empty]
        c = F.normalize(new, dim=1)
    return c


@dataclass
class ClassModel:
    protos: torch.Tensor  # (n,d)
    gram: Optional[torch.Tensor]  # (d,d)


class ProtoGram:
    def __init__(self, n_protos: int = 5, kmeans_iters: int = 10, use_gram: bool = True,
                 fg_thresh: float = 0.5):
        self.n_protos = n_protos
        self.kmeans_iters = kmeans_iters
        self.use_gram = use_gram
        self.fg_thresh = fg_thresh

    def fit(self, feats: torch.Tensor, masks: torch.Tensor,
            gen: Optional[torch.Generator] = None) -> List[ClassModel]:
        """feats: (K,d,h,w), masks: (K,h,w) foreground fraction. Returns [bg, fg] models."""
        d = feats.shape[1]
        f = F.normalize(feats, dim=1).permute(0, 2, 3, 1).reshape(-1, d)
        m = masks.reshape(-1)
        fg_idx = m >= self.fg_thresh
        # tiny objects: fall back to the patches with the largest foreground fraction
        if fg_idx.sum() == 0:
            fg_idx = m >= m.max().clamp_min(1e-6)
        bg_idx = ~fg_idx
        if bg_idx.sum() == 0:
            bg_idx = m <= m.min()
        models = []
        for idx in (bg_idx, fg_idx):
            fc = f[idx]
            protos = spherical_kmeans(fc, self.n_protos, self.kmeans_iters, gen)
            gram = (fc.T @ fc) / fc.shape[0] if self.use_gram else None
            models.append(ClassModel(protos, gram))
        return models

    def score(self, models: List[ClassModel], q: torch.Tensor) -> torch.Tensor:
        """q: (Q,d,h,w) -> class scores (Q,2,h,w) in [0,1]."""
        Q, d, h, w = q.shape
        qn = F.normalize(q, dim=1).flatten(2)  # (Q,d,P)
        out = []
        for cm in models:
            maps = torch.einsum("nd,qdp->qnp", cm.protos, qn).clamp_min(0)  # (Q,n,P)
            if cm.gram is not None:
                g = (qn * torch.einsum("de,qep->qdp", cm.gram, qn)).sum(1)  # (Q,P)
                gmin = g.amin(1, keepdim=True)
                gmax = g.amax(1, keepdim=True)
                g = (g - gmin) / (gmax - gmin).clamp_min(1e-8)
                maps = torch.cat([maps, g[:, None]], 1)
            out.append(maps.mean(1) * maps.amax(1))
        return torch.stack(out, 1).view(Q, 2, h, w)
