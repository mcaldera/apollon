"""Phase-5 student: same interface as the teacher (backbone + one linear head per task), small backbone.

`forward` returns only the heads, so the exported ONNX graph is exactly what the app runs. `forward_train` also
returns a linear projection of the pooled feature into the teacher's feature space for feature distillation;
the projection is training-only.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from apollon.models.backbone import Backbone
from apollon.models.teacher import Teacher


class Student(Teacher):
    def __init__(self, backbone: Backbone, sizes: dict[str, int], teacher_dim: int, dropout: float = 0.1):
        super().__init__(backbone, sizes, dropout)
        self.proj = nn.Linear(backbone.dim, teacher_dim)

    def forward_train(self, x01: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        f = self.backbone(x01)
        fd = self.drop(f)
        return {k: h(fd) for k, h in self.heads.items()}, self.proj(f)
