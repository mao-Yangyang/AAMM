from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFn.apply(x, self.alpha)


def masked_softmax(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    mask = mask.bool()
    masked_logits = logits.masked_fill(~mask, -1e4)
    weights = torch.softmax(masked_logits, dim=dim) * mask.float()
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-6)


def masked_sliding_average(x: Tensor, valid_mask: Tensor, kernel_size: int) -> Tensor:
    if kernel_size <= 1:
        return x * valid_mask.unsqueeze(-1).float()

    mask = valid_mask.unsqueeze(-1).float()
    left = (kernel_size - 1) // 2
    right = kernel_size // 2

    x_t = (x * mask).transpose(1, 2)
    mask_t = mask.transpose(1, 2)
    x_t = F.pad(x_t, (left, right))
    mask_t = F.pad(mask_t, (left, right))

    sums = F.avg_pool1d(x_t, kernel_size=kernel_size, stride=1) * kernel_size
    counts = F.avg_pool1d(mask_t, kernel_size=kernel_size, stride=1) * kernel_size
    averaged = sums / counts.clamp_min(1.0)
    return averaged.transpose(1, 2)


class SegmentAffectiveScorer(nn.Module):
    def __init__(self, hidden_dim: int, quality_dim: int, dropout: float):
        super().__init__()
        self.aff_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.miss_encoder = nn.Sequential(
            nn.LayerNorm(quality_dim),
            nn.Linear(quality_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scale_selector = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.aff_score = nn.Linear(hidden_dim, 1)
        self.miss_score = nn.Linear(hidden_dim, 1)
        self.gate_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + quality_dim),
            nn.Linear(hidden_dim * 2 + quality_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.gate_head[-1].bias, 1.5)

    def forward(
        self,
        fine: Tensor,
        quality: Tensor,
        valid_mask: Tensor,
        segment_scales: Iterable[int],
    ) -> Dict[str, Tensor]:
        scale_items: List[Tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for scale in segment_scales:
            pooled_fine = masked_sliding_average(fine, valid_mask, scale)
            pooled_quality = masked_sliding_average(quality, valid_mask, scale)
            z_aff = self.aff_encoder(pooled_fine)
            z_miss = self.miss_encoder(pooled_quality)
            scale_logit = self.scale_selector(torch.cat([z_aff, z_miss], dim=-1))
            scale_items.append((z_aff, z_miss, pooled_quality, scale_logit))

        z_aff_stack = torch.stack([item[0] for item in scale_items], dim=2)
        z_miss_stack = torch.stack([item[1] for item in scale_items], dim=2)
        q_stack = torch.stack([item[2] for item in scale_items], dim=2)
        scale_logits = torch.cat([item[3] for item in scale_items], dim=-1)
        scale_weights = torch.softmax(scale_logits, dim=-1).unsqueeze(-1)

        z_aff = (z_aff_stack * scale_weights).sum(dim=2)
        z_miss = (z_miss_stack * scale_weights).sum(dim=2)
        q_context = (q_stack * scale_weights).sum(dim=2)

        aff_score = torch.sigmoid(self.aff_score(z_aff)).squeeze(-1)
        miss_score = torch.sigmoid(self.miss_score(z_miss)).squeeze(-1)
        gate = torch.sigmoid(self.gate_head(torch.cat([z_aff, z_miss, q_context], dim=-1))).squeeze(-1)

        valid = valid_mask.float()
        aff_score = aff_score * valid
        miss_score = miss_score * valid
        gate = gate * valid

        return {
            "z_aff": z_aff,
            "z_miss": z_miss,
            "aff_score": aff_score,
            "miss_score": miss_score,
            "gate": gate,
            "scale_weights": scale_weights.squeeze(-1),
        }


class AffectiveInformationErasingModule(nn.Module):
    """Module 1: erase affectively irrelevant local segments."""

    def __init__(
        self,
        hidden_dim: int = 128,
        quality_dim: int = 4,
        segment_scales: Iterable[int] = (1, 2, 5, 10),
        dropout: float = 0.1,
        grl_alpha: float = 1.0,
        erase_strength: float = 1.0,
    ):
        super().__init__()
        self.segment_scales = tuple(segment_scales)
        self.erase_strength = float(erase_strength)
        self.scorers = nn.ModuleDict(
            {
                modality: SegmentAffectiveScorer(hidden_dim, quality_dim, dropout)
                for modality in MODALITIES
            }
        )
        self.mask_tokens = nn.ParameterDict(
            {modality: nn.Parameter(torch.zeros(1, 1, hidden_dim)) for modality in MODALITIES}
        )
        self.aff_predictors = nn.ModuleDict(
            {modality: self._make_predictor(hidden_dim, dropout) for modality in MODALITIES}
        )
        self.miss_predictors = nn.ModuleDict(
            {modality: self._make_predictor(hidden_dim, dropout) for modality in MODALITIES}
        )
        self.erase_predictors = nn.ModuleDict(
            {modality: self._make_predictor(hidden_dim, dropout) for modality in MODALITIES}
        )
        self.grl = GradientReversalLayer(alpha=grl_alpha)

    @staticmethod
    def _make_predictor(hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        fine: Dict[str, Tensor],
        quality: Dict[str, Tensor],
        valid_masks: Dict[str, Tensor],
    ) -> Dict[str, Dict[str, Tensor]]:
        erased = {}
        gates = {}
        erase_masks = {}
        preserve_masks = {}
        aff_scores = {}
        miss_scores = {}
        aff_z = {}
        miss_z = {}
        aff_preds = {}
        miss_preds = {}
        erase_preds = {}
        scale_weights = {}

        for modality in MODALITIES:
            scores = self.scorers[modality](
                fine[modality],
                quality[modality],
                valid_masks[modality],
                self.segment_scales,
            )
            raw_gate = scores["gate"]
            valid = valid_masks[modality].float()
            gate = 1.0 - self.erase_strength * (1.0 - raw_gate)
            gate = gate.clamp(0.0, 1.0) * valid
            mask_token = self.mask_tokens[modality].to(fine[modality].dtype)
            erased_modality = gate.unsqueeze(-1) * fine[modality] + (1.0 - gate).unsqueeze(-1) * mask_token
            erased_modality = erased_modality.masked_fill(~valid_masks[modality].unsqueeze(-1), 0.0)

            erase_mask = (1.0 - gate) * valid
            preserve_mask = scores["miss_score"] * valid_masks[modality].float()

            aff_attention = masked_softmax(scores["aff_score"], valid_masks[modality], dim=1)
            miss_attention = masked_softmax(scores["miss_score"], valid_masks[modality], dim=1)
            erase_attention = erase_mask / erase_mask.sum(dim=1, keepdim=True).clamp_min(1e-6)

            aff_summary = torch.bmm(aff_attention.unsqueeze(1), scores["z_aff"]).squeeze(1)
            miss_summary = torch.bmm(miss_attention.unsqueeze(1), scores["z_miss"]).squeeze(1)
            erase_summary = torch.bmm(erase_attention.unsqueeze(1), fine[modality]).squeeze(1)

            erased[modality] = erased_modality
            gates[modality] = gate
            erase_masks[modality] = erase_mask
            preserve_masks[modality] = preserve_mask
            aff_scores[modality] = scores["aff_score"]
            miss_scores[modality] = scores["miss_score"]
            aff_z[modality] = scores["z_aff"]
            miss_z[modality] = scores["z_miss"]
            aff_preds[modality] = self.aff_predictors[modality](aff_summary)
            miss_preds[modality] = self.miss_predictors[modality](miss_summary)
            erase_preds[modality] = self.erase_predictors[modality](self.grl(erase_summary))
            scale_weights[modality] = scores["scale_weights"]

        return {
            "erased": erased,
            "gates": gates,
            "erase_masks": erase_masks,
            "preserve_masks": preserve_masks,
            "aff_scores": aff_scores,
            "miss_scores": miss_scores,
            "aff_z": aff_z,
            "miss_z": miss_z,
            "aff_preds": aff_preds,
            "miss_preds": miss_preds,
            "erase_preds": erase_preds,
            "scale_weights": scale_weights,
        }
