"""Convert raw datasets into the unified layout used by `augvote.data.FSSDataset`:

    <out>/<class>/img/<stem>.<ext>      (image copied as is)
    <out>/<class>/mask/<stem>.png       (binary mask, 0/255)

Each sub-command matches the usual download layout of one dataset. Raw layouts differ between
mirrors, so the converters search a little and print what they found. ALWAYS check the printed
class / image counts against the numbers in the PATNet paper before running experiments.

    python -m augvote.prepare_data fss1000  --src raw/FSS-1000 --out data/fss1000 --split-file test.txt
    python -m augvote.prepare_data deepglobe --src raw/Deepglobe --out data/deepglobe
        (PATNet pre-processed folders, or the raw Kaggle land-cover release: tiled automatically)
    python -m augvote.prepare_data isic     --src raw/ISIC --out data/isic --class-csv class_id.csv
        (class_id.csv = PATNet data/isic/class_id.csv: 3 classes nevus / melanoma / ...)
    python -m augvote.prepare_data chest    --src raw/LungSegmentation --out data/chest
    python -m augvote.prepare_data kvasir   --src raw/Kvasir-SEG --out data/kvasir
    python -m augvote.prepare_data suim     --src raw/SUIM/TEST --out data/suim
    python -m augvote.prepare_data generic  --img-dir X --mask-dir Y --class-name lesion --out data/mine
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from PIL import Image

from .data import IMG_EXTS, binarize

Image.MAX_IMAGE_PIXELS = None


def _files(d: str, exts=IMG_EXTS) -> Dict[str, str]:
    return {os.path.splitext(f)[0]: os.path.join(d, f) for f in sorted(os.listdir(d))
            if os.path.splitext(f)[1].lower() in exts}


def _match(stem: str, masks: Dict[str, str], suffixes=("", "_mask", "_segmentation", "_gt")):
    for s in suffixes:
        if stem + s in masks:
            return masks[stem + s]
    return None


MAX_SIDE = 0  # set by --max-side: shrink large images (and masks) when writing


def _write(out: str, cls: str, img_path: Optional[str], mask: np.ndarray, stem: Optional[str] = None,
           min_fg: int = 1, img: Optional[Image.Image] = None) -> bool:
    """Write one image/mask pair. Pass either img_path (copied, or resized if > MAX_SIDE) or a PIL
    image `img` (saved as JPEG)."""
    if mask.sum() < min_fg:
        return False
    stem = stem or os.path.splitext(os.path.basename(img_path))[0]
    os.makedirs(os.path.join(out, cls, "img"), exist_ok=True)
    os.makedirs(os.path.join(out, cls, "mask"), exist_ok=True)
    m = Image.fromarray(mask.astype(np.uint8) * 255)
    if img is None:
        with Image.open(img_path) as im:
            big = MAX_SIDE and max(im.size) > MAX_SIDE
            if big:
                img = im.convert("RGB")
        if not big:
            shutil.copy(img_path, os.path.join(out, cls, "img", stem + os.path.splitext(img_path)[1].lower()))
    if img is not None:
        if MAX_SIDE and max(img.size) > MAX_SIDE:
            scale = MAX_SIDE / max(img.size)
            size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
            img = img.resize(size, Image.BICUBIC)
        if m.size != img.size:
            m = m.resize(img.size, Image.NEAREST)
        img.convert("RGB").save(os.path.join(out, cls, "img", stem + ".jpg"), quality=95)
    m.save(os.path.join(out, cls, "mask", stem + ".png"))
    return True


def _pairs_to(out: str, cls: str, pairs: Iterable[Tuple[str, str]], counter: Counter):
    for img, msk in pairs:
        if _write(out, cls, img, binarize(np.array(Image.open(msk)))):
            counter[cls] += 1


def _report(counter: Counter, out: str):
    print(f"wrote {sum(counter.values())} images in {len(counter)} classes -> {out}")
    for c, n in sorted(counter.items())[:10]:
        print(f"  {c}: {n}")
    if len(counter) > 10:
        print(f"  ... ({len(counter) - 10} more classes)")


# ---------------------------------------------------------------- datasets
def fss1000(a):
    """Class folders with <n>.jpg + <n>.png side by side (any nesting depth)."""
    keep = None
    if a.split_file:
        with open(a.split_file) as f:
            keep = {line.strip() for line in f if line.strip()}
    c = Counter()
    for root, _, files in os.walk(a.src):
        jpgs = {os.path.splitext(f)[0]: f for f in files if f.lower().endswith(".jpg")}
        pngs = {os.path.splitext(f)[0]: f for f in files if f.lower().endswith(".png")}
        common = sorted(set(jpgs) & set(pngs))
        cls = os.path.basename(root)
        if not common or (keep is not None and cls not in keep):
            continue
        _pairs_to(a.out, cls, [(os.path.join(root, jpgs[s]), os.path.join(root, pngs[s]))
                               for s in common], c)
    if keep is not None:
        missing = keep - set(c)
        if missing:
            print(f"WARNING: {len(missing)} classes in split file not found, e.g. {sorted(missing)[:5]}")
    _report(c, a.out)


def deepglobe(a):
    """PATNet's pre-processed DeepGlobe: <cls>/.../origin/*.jpg and <cls>/.../groundtruth/*.png."""
    c = Counter()
    for root, dirs, _ in os.walk(a.src):
        if "origin" in dirs and "groundtruth" in dirs:
            rel = os.path.relpath(root, a.src).split(os.sep)
            if a.class_level is not None and len(rel) > a.class_level:
                cls = rel[a.class_level]
            elif os.path.basename(root) == "test":  # PATNet: <cls>/test/{origin,groundtruth}
                cls = os.path.basename(os.path.dirname(root))
            else:
                cls = rel[0] if rel[0] != "." else os.path.basename(root)
            imgs = _files(os.path.join(root, "origin"))
            masks = _files(os.path.join(root, "groundtruth"))
            pairs = [(p, _match(s, masks)) for s, p in imgs.items()]
            _pairs_to(a.out, cls, [(i, m) for i, m in pairs if m], c)
    if not c:
        print("no PATNet origin/ + groundtruth/ folders: trying the raw Kaggle land-cover release")
        return deepglobe_raw(a)
    _report(c, a.out)


# PATNet data/preprocess.py step 3 lists these colours in OpenCV BGR order; converted to RGB here.
DEEPGLOBE_CLASSES = {  # PATNet class id -> (name, RGB)
    "1_agriculture": (255, 255, 0), "2_urban": (0, 255, 255), "3_rangeland": (255, 0, 255),
    "4_forest": (0, 255, 0), "5_water": (0, 0, 255), "6_barren": (255, 255, 255),
}


def deepglobe_raw(a):
    """Raw DeepGlobe Land Cover (Kaggle balraj98/deepglobe-land-cover-classification-dataset):
    <id>_sat.jpg + <id>_mask.png, 2448x2448. Reproduces PATNet data/preprocess.py:
      1) cut each image into 6x6 tiles (408x408)
      2) keep a tile only if its mask has >1 colour and every colour covers > 4.8% of it
      3) one binary mask per land-cover class present (unknown/black is never a class)
    Difference: mask colours are thresholded at 128 first (PATNet compares exact colours)."""
    for root, _, files in os.walk(a.src):
        if "class_dict.csv" in files:
            txt = open(os.path.join(root, "class_dict.csv")).read().lower()
            if "road" in txt and "forest" not in txt:
                raise SystemExit("this is DeepGlobe *Road Extraction*, not Land Cover. Download "
                                 "kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset")
    pairs = []
    for root, _, files in os.walk(a.src):
        fs = set(files)
        for f in sorted(files):
            if f.endswith("_sat.jpg") and f.replace("_sat.jpg", "_mask.png") in fs:
                pairs.append((os.path.join(root, f), os.path.join(root, f.replace("_sat.jpg", "_mask.png"))))
    if not pairs:
        raise SystemExit(f"no *_sat.jpg / *_mask.png pairs under {a.src}")
    print(f"{len(pairs)} raw DeepGlobe images -> tiling 6x6")
    codes = {name: (r // 255) * 4 + (g // 255) * 2 + (b // 255) for name, (r, g, b) in DEEPGLOBE_CLASSES.items()}
    c = Counter()
    kept = 0
    for img_p, msk_p in pairs:
        img = Image.open(img_p).convert("RGB")
        rgb = (np.array(Image.open(msk_p).convert("RGB")) > 127).astype(np.uint8)
        code = rgb[..., 0] * 4 + rgb[..., 1] * 2 + rgb[..., 2]
        H, W = code.shape
        base = os.path.basename(img_p).replace("_sat.jpg", "")
        for i in range(6):
            for j in range(6):
                y0, y1, x0, x1 = i * H // 6, (i + 1) * H // 6, j * W // 6, (j + 1) * W // 6
                tile = code[y0:y1, x0:x1]
                vals, counts = np.unique(tile, return_counts=True)
                if len(vals) < 2 or counts.min() / tile.size <= 0.048:
                    continue
                kept += 1
                crop = img.crop((x0, y0, x1, y1))
                for name, cc in codes.items():
                    m = tile == cc
                    if m.any() and _write(a.out, name, None, m, stem=f"{base}_{i}{j}", img=crop):
                        c[name] += 1
    print(f"kept {kept} tiles")
    _report(c, a.out)


def isic(a):
    """ISIC 2018 Task 1. Images: *Input*/ (optionally split into class sub-folders);
    masks: *GroundTruth*/<stem>_segmentation.png. Classes from --class-csv (stem,class),
    from image sub-folders, or a single class 'lesion'."""
    dirs = [r for r, _, _ in os.walk(a.src)]
    img_root = a.img_dir or next((d for d in dirs if "training_input" in os.path.basename(d).lower()), None)
    mask_root = a.mask_dir or next((d for d in dirs if "training_groundtruth" in os.path.basename(d).lower()), None)
    if not img_root or not mask_root:
        raise SystemExit("could not find *Input* / *GroundTruth* folders; pass --img-dir/--mask-dir")
    masks = {}
    for root, _, _ in os.walk(mask_root):
        masks.update(_files(root, (".png",)))
    labels = {}
    if a.class_csv:
        with open(a.class_csv) as f:
            for row in csv.reader(f):  # PATNet data/isic/class_id.csv: "ID,Class" header
                if len(row) >= 2 and row[0].strip().lower() != "id":
                    labels[os.path.splitext(row[0].strip())[0]] = row[1].strip()
    c = Counter()
    for root, _, _ in os.walk(img_root):
        sub = os.path.relpath(root, img_root)
        for stem, p in _files(root).items():
            cls = labels.get(stem) or (sub.split(os.sep)[0] if sub != "." else "lesion")
            if a.class_csv and stem not in labels:
                continue
            m = _match(stem, masks)
            if m:
                _pairs_to(a.out, cls, [(p, m)], c)
    _report(c, a.out)


def chest(a):
    """Lung segmentation (Montgomery + Shenzhen): CXR_png/*.png and masks/*(_mask).png."""
    img_dir, mask_dir = a.img_dir, a.mask_dir
    if not img_dir:  # Kaggle zip nests it, e.g. "Lung Segmentation/CXR_png"
        img_dir = next((r for r, _, _ in os.walk(a.src) if os.path.basename(r) == "CXR_png"), None)
        if not img_dir:
            raise SystemExit(f"no CXR_png folder under {a.src}; pass --img-dir/--mask-dir")
    mask_dir = mask_dir or os.path.join(os.path.dirname(img_dir), "masks")
    masks = _files(mask_dir, (".png",))
    if not a.all_masks:
        # PATNet's loader maps <id>_mask.png -> <id>.png, so only the 566 Shenzhen masks
        # (CHNCXR_*_mask.png) are used; the 138 Montgomery masks have no "_mask" suffix.
        masks = {k: v for k, v in masks.items() if k.endswith("_mask")}
    c = Counter()
    for stem, p in _files(img_dir).items():
        m = _match(stem, masks)
        if m:
            _pairs_to(a.out, "lung", [(p, m)], c)
    _report(c, a.out)


def kvasir(a):
    img_dir = a.img_dir or os.path.join(a.src, "images")
    mask_dir = a.mask_dir or os.path.join(a.src, "masks")
    masks = _files(mask_dir)
    c = Counter()
    for stem, p in _files(img_dir).items():
        m = _match(stem, masks)
        if m:
            _pairs_to(a.out, "polyp", [(p, m)], c)
    _report(c, a.out)


SUIM_COLORS = {  # RGB codes from the SUIM paper; BW (0,0,0) = background waterbody (skipped)
    "human_divers": (0, 0, 1), "plants": (0, 1, 0), "wrecks": (0, 1, 1), "robots": (1, 0, 0),
    "reefs": (1, 0, 1), "fish": (1, 1, 0), "seafloor": (1, 1, 1),
}


def suim(a):
    """SUIM: images/*.jpg and masks/*.bmp with RGB colour-coded classes (TEST split by default)."""
    src = a.src
    if src and not os.path.isdir(os.path.join(src, "images")):
        src = next((r for r, _, _ in os.walk(src) if os.path.basename(r).upper() == "TEST"
                    and os.path.isdir(os.path.join(r, "images"))), src)
    img_dir = a.img_dir or os.path.join(src, "images")
    mask_dir = a.mask_dir or os.path.join(src, "masks")
    masks = _files(mask_dir)
    c = Counter()
    for stem, p in _files(img_dir).items():
        m = _match(stem, masks)
        if not m:
            continue
        rgb = np.array(Image.open(m).convert("RGB")) > 127
        for cls, code in SUIM_COLORS.items():
            binm = np.all(rgb == np.array(code, dtype=bool), axis=2)
            if binm.mean() >= a.min_frac and _write(a.out, cls, p, binm):
                c[cls] += 1
    _report(c, a.out)


def generic(a):
    masks = _files(a.mask_dir)
    c = Counter()
    for stem, p in _files(a.img_dir).items():
        m = _match(stem, masks, ("", a.mask_suffix))
        if m:
            _pairs_to(a.out, a.class_name, [(p, m)], c)
    _report(c, a.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("fss1000", fss1000), ("deepglobe", deepglobe), ("isic", isic),
                     ("chest", chest), ("kvasir", kvasir), ("suim", suim), ("generic", generic)]:
        p = sp.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out", required=True)
        p.add_argument("--src", default=None)
        p.add_argument("--img-dir", default=None)
        p.add_argument("--mask-dir", default=None)
        p.add_argument("--max-side", type=int, default=0,
                       help="resize images whose longer side exceeds this (0 = keep original)")
        if name == "fss1000":
            p.add_argument("--split-file", default=None,
                           help="class list, e.g. HSNet data/splits/fss/test.txt")
        if name == "deepglobe":
            p.add_argument("--class-level", type=int, default=None,
                           help="which path component under --src is the class (default: first)")
        if name == "chest":
            p.add_argument("--all-masks", action="store_true",
                           help="also use the 138 Montgomery masks (PATNet protocol uses 566)")
        if name == "isic":
            p.add_argument("--class-csv", default=None)
        if name == "suim":
            p.add_argument("--min-frac", type=float, default=0.01)
        if name == "generic":
            p.add_argument("--class-name", required=True)
            p.add_argument("--mask-suffix", default="")
    a = ap.parse_args()
    global MAX_SIDE
    MAX_SIDE = a.max_side
    if os.path.isdir(a.out) and os.listdir(a.out):
        print(f"note: {a.out} is not empty, files will be added/overwritten")
    a.fn(a)


if __name__ == "__main__":
    main()
