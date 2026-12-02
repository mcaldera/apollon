"""Unified access to pretrained image backbones.

Every backbone takes aligned face crops as float tensors (B,3,224,224) in [0,1] and returns a pooled
embedding (B, D). Model-specific normalization happens inside the wrapper, so callers never need to know it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from apollon import paths


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    family: str  # "open_clip" | "timm" | "farl"
    model_id: str
    pretrained: str | None
    license: str
    note: str = ""


BACKBONES: dict[str, BackboneSpec] = {
    s.name: s
    for s in [
        BackboneSpec("clip_b16", "open_clip", "ViT-B-16", "openai", "MIT"),
        BackboneSpec("clip_l14", "open_clip", "ViT-L-14", "openai", "MIT"),
        BackboneSpec("siglip2_b16", "open_clip", "ViT-B-16-SigLIP2", "webli", "Apache-2.0"),
        BackboneSpec("siglip2_so400m", "open_clip", "ViT-SO400M-14-SigLIP2", "webli", "Apache-2.0"),
        BackboneSpec("dinov2_b14", "timm", "vit_base_patch14_dinov2.lvd142m", None, "Apache-2.0"),
        BackboneSpec("dinov2_l14", "timm", "vit_large_patch14_dinov2.lvd142m", None, "Apache-2.0"),
        BackboneSpec("dinov3_b16", "timm", "vit_base_patch16_dinov3.lvd1689m", None, "DINOv3 License",
                     "check terms before any commercial use"),
        BackboneSpec("dinov3_l16", "timm", "vit_large_patch16_dinov3.lvd1689m", None, "DINOv3 License",
                     "check terms before any commercial use"),
        BackboneSpec("farl_b16", "farl", "ViT-B-16",
                     "FaRL-Base-Patch16-LAIONFace20M-ep64.pth", "MIT code; LAION-Face weights (check)",
                     "CLIP ViT-B/16 further pretrained on 20M face image-text pairs"),
        # Phase-5 student candidates (small, browser/phone-friendly, permissive licenses)
        BackboneSpec("vit_s16", "timm", "vit_small_patch16_224.augreg_in21k", None, "Apache-2.0",
                     "student: plain ViT-S/16, 22M params"),
        BackboneSpec("mnv4_conv_m", "timm", "mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k", None, "Apache-2.0",
                     "student: MobileNetV4 conv-medium, ~10M params, phone-NPU friendly"),
    ]
}

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class Backbone(nn.Module):
    def __init__(self, trunk: nn.Module, dim: int, mean, std, forward_fn):
        super().__init__()
        self.trunk = trunk
        self.dim = dim
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self._fwd = forward_fn

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        return self._fwd(self.trunk, (x01 - self.mean) / self.std)


def load_backbone(name: str, img_size: int = 224) -> Backbone:
    spec = BACKBONES[name]
    if spec.family in ("open_clip", "farl"):
        import open_clip

        if spec.family == "farl":
            # FaRL ships OpenAI-CLIP-format weights; open_clip's VisionTransformer uses the same key names.
            model = open_clip.create_model(spec.model_id, pretrained=None, force_quick_gelu=True)
            sd = torch.load(paths.MODELS / "farl" / spec.pretrained, map_location="cpu", weights_only=True)
            vis = {k[len("visual."):]: v for k, v in sd["state_dict"].items() if k.startswith("visual.")}
            # drop FaRL's masked-image-modeling extras (mask_token, lm_transformer, ln_lm, lm_head)
            vis = {k: v for k, v in vis.items() if not k.startswith(("mask_token", "lm_", "ln_lm"))}
            model.visual.load_state_dict(vis, strict=True)
            mean, std = CLIP_MEAN, CLIP_STD
        else:
            # OpenAI CLIP weights were trained with QuickGELU; without forcing it the features are subtly wrong.
            model, _, pp = open_clip.create_model_and_transforms(
                spec.model_id, pretrained=spec.pretrained, force_quick_gelu=spec.pretrained == "openai"
            )
            norm = [t for t in pp.transforms if t.__class__.__name__ == "Normalize"][0]
            mean, std = tuple(norm.mean), tuple(norm.std)
        visual = model.visual.float()
        dim = model.visual.output_dim if hasattr(model.visual, "output_dim") else None
        with torch.no_grad():
            dim = visual(torch.zeros(1, 3, img_size, img_size)).shape[-1] if dim is None else dim
        return Backbone(visual, dim, mean, std, lambda m, x: m(x)).eval()

    import timm

    kw = {"img_size": img_size} if "vit" in spec.model_id else {}  # CNNs take any input size
    m = timm.create_model(spec.model_id, pretrained=True, num_classes=0, **kw)
    cfg = m.pretrained_cfg
    # pooled output size; not always num_features (MobileNetV4 has a conv head after pooling: 960 -> 1280)
    dim = getattr(m, "head_hidden_size", None) or m.num_features
    return Backbone(m, dim, cfg["mean"], cfg["std"], lambda mm, x: mm(x)).eval()
