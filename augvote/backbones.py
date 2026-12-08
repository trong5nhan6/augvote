"""Frozen ViT backbones (DINOv3 / DINOv2) that return patch features from many layers.

All models are loaded through Hugging Face `transformers`. DINOv3 checkpoints are
gated: accept the licence on the model page and log in with `huggingface-cli login`
(or set HF_TOKEN) before use.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

BACKBONES = {
    # DINOv3 (patch 16, 4 register tokens)
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3_vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    # DINOv2 (patch 14, no registers)
    "dinov2_vits14": "facebook/dinov2-small",
    "dinov2_vitb14": "facebook/dinov2-base",
    "dinov2_vitl14": "facebook/dinov2-large",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _tiny_random_model():
    """A small randomly initialised DINOv2 used only by the smoke test (no download)."""
    from transformers import Dinov2Config, Dinov2Model

    cfg = Dinov2Config(hidden_size=64, num_hidden_layers=6, num_attention_heads=4,
                       intermediate_size=128, patch_size=16, image_size=128)
    return Dinov2Model(cfg)


class MultiLayerBackbone(nn.Module):
    """Wraps a HF ViT and returns {layer_index: (B, C, h, w)} patch-feature maps.

    Layer indices follow `hidden_states`: 0 is the patch embedding, 1..L are block outputs.
    """

    def __init__(self, name: str, device: str = "cuda", fp16: bool = True,
                 apply_norm: bool = True):
        super().__init__()
        self.name = name
        self.device = torch.device(device)
        # half precision on GPU: bf16 where supported (Ampere/Ada/Hopper: A100, L4, H100; DINOv3
        # was trained in bf16), otherwise fp16 (T4). `fp16=False` forces fp32.
        if fp16 and self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        if name == "tiny_random":
            model = _tiny_random_model()
        else:
            from transformers import AutoModel

            hf_id = BACKBONES.get(name, name)
            try:
                model = AutoModel.from_pretrained(hf_id, dtype=self.dtype)
            except TypeError:  # older transformers
                model = AutoModel.from_pretrained(hf_id, torch_dtype=self.dtype)
        self.model = model.to(self.device, self.dtype).eval()
        cfg = self.model.config
        ps = cfg.patch_size
        self.patch = ps if isinstance(ps, int) else ps[0]
        self.n_reg = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.num_layers = int(cfg.num_hidden_layers)
        norm = getattr(self.model, "norm", None)
        if norm is None:
            norm = getattr(self.model, "layernorm", None)
        self.norm = norm
        self.apply_norm = apply_norm and norm is not None

    def parse_layers(self, spec: str) -> List[int]:
        """'last6' -> last 6 blocks, 'all' -> every block, '4,8,12' -> explicit list."""
        spec = spec.strip().lower()
        L = self.num_layers
        if spec == "all":
            return list(range(1, L + 1))
        if spec.startswith("last"):
            n = int(spec[4:])
            return list(range(max(1, L - n + 1), L + 1))
        layers = [int(s) for s in spec.split(",") if s.strip()]
        for l in layers:
            if not 1 <= l <= L:
                raise ValueError(f"layer {l} out of range 1..{L}")
        return layers

    def image_size(self, requested: int) -> int:
        """Round the input size to a multiple of the patch size."""
        return max(self.patch, int(round(requested / self.patch)) * self.patch)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, layers: List[int],
                chunk: Optional[int] = None) -> Dict[int, torch.Tensor]:
        """x: (B,3,H,W) normalised images. Returns float32 maps on self.device."""
        B, _, H, W = x.shape
        h, w = H // self.patch, W // self.patch
        chunk = chunk or B
        outs: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        for i in range(0, B, chunk):
            xb = x[i:i + chunk].to(self.device, self.dtype)
            hs = self.model(pixel_values=xb, output_hidden_states=True).hidden_states
            for l in layers:
                t = hs[l]
                if self.apply_norm:
                    t = self.norm(t)
                t = t[:, 1 + self.n_reg:, :]
                if t.shape[1] != h * w:
                    raise RuntimeError(
                        f"token count {t.shape[1]} != {h}x{w}; check register tokens for {self.name}")
                outs[l].append(t.transpose(1, 2).reshape(t.shape[0], -1, h, w).float())
        return {l: torch.cat(v, 0) for l, v in outs.items()}
