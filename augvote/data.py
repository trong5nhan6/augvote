"""Unified few-shot segmentation dataset + deterministic episode sampling.

Every dataset is first converted (see `augvote.prepare_data`) to:

    <root>/<class_name>/img/<stem>.<jpg|png|...>
    <root>/<class_name>/mask/<stem>.png      # binary, 0 = background, 255 = foreground
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .backbones import IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def binarize(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        # drop an alpha channel: FSS-1000 masks are RGBA with alpha = 255 everywhere, which would
        # turn every pixel into foreground
        if arr.shape[2] in (2, 4):
            arr = arr[..., :-1]
        arr = arr.max(axis=2)
    return arr > 0 if arr.max() <= 1 else arr > 127


class FSSDataset:
    def __init__(self, root: str, min_items: int = 2):
        if not os.path.isdir(root):
            raise FileNotFoundError(f"dataset root not found: {root}")
        self.root = root
        self.items: Dict[str, List[Tuple[str, str]]] = {}
        for cls in sorted(os.listdir(root)):
            img_dir, mask_dir = os.path.join(root, cls, "img"), os.path.join(root, cls, "mask")
            if not (os.path.isdir(img_dir) and os.path.isdir(mask_dir)):
                continue
            masks = {os.path.splitext(f)[0]: f for f in os.listdir(mask_dir)}
            pairs = []
            for f in sorted(os.listdir(img_dir)):
                stem, ext = os.path.splitext(f)
                if ext.lower() in IMG_EXTS and stem in masks:
                    pairs.append((os.path.join(img_dir, f), os.path.join(mask_dir, masks[stem])))
            if len(pairs) >= min_items:
                self.items[cls] = pairs
        self.classes = sorted(self.items)
        if not self.classes:
            raise RuntimeError(f"no usable classes under {root}")

    def __repr__(self):
        n = sum(len(v) for v in self.items.values())
        return f"FSSDataset({self.root}, classes={len(self.classes)}, images={n})"

    @staticmethod
    def load(pair: Tuple[str, str]) -> Tuple[Image.Image, np.ndarray]:
        img = Image.open(pair[0]).convert("RGB")
        mask = binarize(np.array(Image.open(pair[1])))
        if mask.shape != (img.height, img.width):
            mask = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(
                img.size, Image.NEAREST)) > 127
        return img, mask


def make_episodes(ds: FSSDataset, n_episodes: int, shots: int, seed: int) -> List[dict]:
    """PATNet convention: class = episode_index % n_classes, then shots+1 distinct random
    images of that class (query first)."""
    rng = random.Random(seed)
    classes = [c for c in ds.classes if len(ds.items[c]) >= shots + 1]
    if not classes:
        raise RuntimeError(f"no class has >= {shots + 1} images")
    episodes = []
    for i in range(n_episodes):
        c = classes[i % len(classes)]
        idx = rng.sample(range(len(ds.items[c])), shots + 1)
        episodes.append({"class": c, "query": idx[0], "supports": idx[1:]})
    return episodes


def load_or_make_episodes(ds: FSSDataset, path: str, n_episodes: int, shots: int,
                          seed: int) -> List[dict]:
    """Episodes are cached to JSON so every method/backbone sees exactly the same ones."""
    if os.path.exists(path):
        with open(path) as f:
            eps = json.load(f)
        if len(eps) >= n_episodes:
            return eps[:n_episodes]
    eps = make_episodes(ds, n_episodes, shots, seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(eps, f)
    return eps


# ---------------------------------------------------------------- tensors
_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def to_uint8_tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous()  # (3,S,S) uint8


def mask_tensor(mask: np.ndarray, size: int) -> torch.Tensor:
    m = Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)
    return torch.from_numpy(np.array(m) > 127)  # (S,S) bool


def normalize(u8: torch.Tensor) -> torch.Tensor:
    """(...,3,H,W) uint8 -> float normalised with ImageNet statistics."""
    return (u8.float() / 255.0 - _MEAN.to(u8.device)) / _STD.to(u8.device)


def lowres_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(N,S,S) bool -> (N,h,w) foreground fraction per patch."""
    return F.interpolate(mask[:, None].float(), size=(h, w), mode="area")[:, 0]
