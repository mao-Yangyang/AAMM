from __future__ import annotations

from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


def causal_sliding_average(x: Tensor, kernel_size: int) -> Tensor:
    if kernel_size <= 1:
        return x
    x_t = x.transpose(1, 2)
    x_t = F.pad(x_t, (kernel_size - 1, 0))
    averaged = F.avg_pool1d(x_t, kernel_size=kernel_size, stride=1)
    return averaged.transpose(1, 2)


class HCAGLikeGenerator(nn.Module):
    """A compact H-CAG-style temporal generator for token completion."""

    def __init__(
        self,
        hidden_dim: int,
        scales: Iterable[int],
        depth: int,
        heads: int,
        dropout: float,
    ):
        super().__init__()
        self.scales = tuple(scales)
        self.scale_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in self.scales
            ]
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(self.scales)))
        self.missing_proj = nn.Linear(1, hidden_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, erased_tokens: Tensor, token_missing: Tensor) -> Tensor:
        contexts: List[Tensor] = []
        for scale, mlp in zip(self.scales, self.scale_mlps):
            contexts.append(mlp(causal_sliding_average(erased_tokens, scale)))
        weights = torch.softmax(self.scale_logits, dim=0)
        context = sum(weight * item for weight, item in zip(weights, contexts))

        h = erased_tokens + context + self.missing_proj(token_missing.unsqueeze(-1))
        h = self.temporal_encoder(h)
        return self.out_proj(h)


class HCAGCompletionModule(nn.Module):
    """Module 2: adapt RECAP's multi-granularity causal completion idea."""

    def __init__(
        self,
        hidden_dim: int = 128,
        hcag_scales: Iterable[int] = (1, 2, 4),
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.generators = nn.ModuleDict(
            {
                modality: HCAGLikeGenerator(hidden_dim, hcag_scales, depth, heads, dropout)
                for modality in MODALITIES
            }
        )

    def forward(
        self,
        original_tokens: Dict[str, Tensor],
        erased_tokens: Dict[str, Tensor],
        token_missing: Dict[str, Tensor],
        token_preserve: Dict[str, Tensor],
    ) -> Dict[str, Dict[str, Tensor]]:
        generated = {}
        completed = {}
        effective_missing = {}
        for modality in MODALITIES:
            missing = (token_missing[modality] * (1.0 - token_preserve[modality])).clamp(0.0, 1.0)
            gen = self.generators[modality](erased_tokens[modality], missing)
            comp = (1.0 - missing).unsqueeze(-1) * erased_tokens[modality] + missing.unsqueeze(-1) * gen
            generated[modality] = gen
            completed[modality] = comp
            effective_missing[modality] = missing

        return {
            "generated": generated,
            "completed": completed,
            "effective_missing": effective_missing,
            "target_tokens": original_tokens,
        }

