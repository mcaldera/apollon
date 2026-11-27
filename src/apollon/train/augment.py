"""Batched GPU augmentation for aligned face crops (uint8 BHWC memmap rows -> normalized-free float B3HW).

Order: face-only context masking (in crop coordinates, so the mask moves with the face) -> one affine warp
(scale / rotation / shift / flip, also does the 256 -> 224 center crop) -> color jitter -> random grayscale.
Eval mode is a plain center crop, identical to scripts/embed.py, plus optional deterministic masking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from apollon.faces.mask import GRAY


@dataclass
class AugConfig:
    p_faceonly: float = 0.5
    scale: tuple[float, float] = (0.9, 1.1)
    shift: float = 0.04  # fraction of the crop
    rot_deg: float = 10.0
    p_flip: float = 0.5
    jitter: float = 0.2  # brightness / contrast / saturation strength
    p_gray: float = 0.15


def _u(n: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(lo, hi)


def mask_outside(x: torch.Tensor, face: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
    """Gray out everything outside `face` (S, S) for the samples where `which` (B,) is True. x: B3SS float."""
    m = which[:, None, None, None] & ~face[None, None]
    return torch.where(m, GRAY / 255.0, x)


def to_input(
    x_u8: torch.Tensor,
    face: torch.Tensor,
    out: int = 224,
    train: bool = False,
    cfg: AugConfig | None = None,
    faceonly: bool | torch.Tensor = False,
) -> torch.Tensor:
    """x_u8: (B, S, S, 3) uint8 on the GPU -> (B, 3, out, out) float in [0, 1].

    `faceonly`: bool for all samples, or a (B,) bool tensor. In train mode it is drawn with cfg.p_faceonly.
    """
    b, s = x_u8.shape[0], x_u8.shape[1]
    dev = x_u8.device
    x = x_u8.permute(0, 3, 1, 2).float().div_(255.0)
    if train:
        cfg = cfg or AugConfig()
        which = torch.rand(b, device=dev) < cfg.p_faceonly
    elif isinstance(faceonly, bool):
        which = torch.full((b,), faceonly, device=dev)
    else:
        which = faceonly.to(dev)
    if which.any():
        x = mask_outside(x, face, which)

    if not train:
        o = (s - out) // 2
        return x[:, :, o : o + out, o : o + out].contiguous()

    # affine warp: output [-1, 1] -> input coords. a = out/s shrinks to the center crop, / scale zooms.
    a = (out / s) / _u(b, *cfg.scale, dev)
    r = _u(b, -cfg.rot_deg, cfg.rot_deg, dev) * (math.pi / 180)
    flip = torch.where(torch.rand(b, device=dev) < cfg.p_flip, -1.0, 1.0)
    t = _u(2 * b, -2 * cfg.shift, 2 * cfg.shift, dev).view(b, 2)
    theta = torch.stack(
        [
            torch.stack([a * torch.cos(r) * flip, -a * torch.sin(r), t[:, 0]], 1),
            torch.stack([a * torch.sin(r) * flip, a * torch.cos(r), t[:, 1]], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, (b, 3, out, out), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    j = cfg.jitter
    x = x * _u(b, 1 - j, 1 + j, dev)[:, None, None, None]
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * _u(b, 1 - j, 1 + j, dev)[:, None, None, None] + mean
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    sat = _u(b, 1 - j, 1 + j, dev)[:, None, None, None]
    sat = torch.where(torch.rand(b, 1, 1, 1, device=dev) < cfg.p_gray, 0.0, sat)
    x = gray + (x - gray) * sat
    return x.clamp_(0, 1)
