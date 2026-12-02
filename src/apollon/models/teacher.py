"""Multi-task teacher: one fine-tuned backbone trunk, one linear head per task.

Heads are trained only on the datasets that label them (masked losses); see scripts/train_teacher.py.
"""

from __future__ import annotations

import re

import torch
import torch.nn as nn

from apollon.models.backbone import Backbone

# parameters that come before the first transformer block (open_clip ViT / timm ViT names)
_EMBED_PREFIXES = (
    "conv1", "class_embedding", "positional_embedding", "ln_pre",
    "patch_embed", "cls_token", "pos_embed", "reg_token", "norm_pre",
    "conv_stem", "bn1",  # timm CNN stems (MobileNet family)
)  # fmt: skip
_NO_DECAY_PREFIXES = ("class_embedding", "positional_embedding", "cls_token", "pos_embed", "reg_token")
_BLOCK_RE = re.compile(r"(?:resblocks|blocks)\.(\d+)\.")


class Teacher(nn.Module):
    def __init__(self, backbone: Backbone, sizes: dict[str, int], dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({k: nn.Linear(backbone.dim, n) for k, n in sizes.items()})

    def forward(self, x01: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.drop(self.backbone(x01))
        return {k: h(f) for k, h in self.heads.items()}

    def set_grad_checkpointing(self, on: bool = True) -> None:
        self.backbone.trunk.set_grad_checkpointing(on)

    def param_groups(self, lr: float, head_lr: float, layer_decay: float, wd: float) -> list[dict]:
        """Layer-wise LR decay: block i gets lr * decay^(L - i); embeddings the smallest, heads `head_lr`.

        No weight decay on 1-D params (norms, biases) and on embeddings/tokens.
        """
        named = list(self.backbone.trunk.named_parameters())
        n_blocks = 1 + max(int(m.group(1)) for n, _ in named if (m := _BLOCK_RE.search(n)))
        top = n_blocks + 1
        groups: dict[tuple[int, bool, float], dict] = {}

        def add(p, layer: int, decay: bool, base: float):
            g = groups.setdefault(
                (layer, decay, base),
                {"params": [], "lr": base * layer_decay ** (top - layer), "weight_decay": wd if decay else 0.0},
            )
            g["params"].append(p)

        for n, p in named:
            if not p.requires_grad:
                continue
            if m := _BLOCK_RE.search(n):
                layer = int(m.group(1)) + 1
            elif n.startswith(_EMBED_PREFIXES):
                layer = 0
            else:  # final norm / projection
                layer = top
            no_decay = p.ndim <= 1 or n.startswith(_NO_DECAY_PREFIXES)
            add(p, layer, not no_decay, lr)
        for n, p in self.named_parameters():  # heads (+ any extra modules of subclasses, e.g. a projection)
            if not n.startswith("backbone.") and p.requires_grad:
                add(p, top, p.ndim > 1, head_lr)
        for g in groups.values():
            g["initial_lr"] = g["lr"]
        return list(groups.values())
