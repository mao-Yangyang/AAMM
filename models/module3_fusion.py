from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


class ReliabilityConflictFusionModule(nn.Module):
    """Module 3: reliability- and conflict-aware multimodal fusion."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.signal_dim = hidden_dim * 3 + 6
        self.value_heads = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(self.signal_dim),
                    nn.Linear(self.signal_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for modality in MODALITIES
            }
        )
        self.weight_heads = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(self.signal_dim),
                    nn.Linear(self.signal_dim, hidden_dim // 2),
                    nn.GELU(),
                    nn.Linear(hidden_dim // 2, 1),
                )
                for modality in MODALITIES
            }
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        original_tokens: Dict[str, Tensor],
        erased_tokens: Dict[str, Tensor],
        completed_tokens: Dict[str, Tensor],
        module1: Dict[str, Dict[str, Tensor]],
        token_signals: Dict[str, Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        original_summary = {m: original_tokens[m].mean(dim=1) for m in MODALITIES}
        erased_summary = {m: erased_tokens[m].mean(dim=1) for m in MODALITIES}
        completed_summary = {m: completed_tokens[m].mean(dim=1) for m in MODALITIES}
        conflict = self._estimate_conflict(completed_summary)

        values = []
        logits = []
        for modality in MODALITIES:
            stats = torch.stack(
                [
                    module1["gates"][modality].mean(dim=1),
                    module1["aff_scores"][modality].mean(dim=1),
                    module1["miss_scores"][modality].mean(dim=1),
                    token_signals["token_missing"][modality].mean(dim=1),
                    token_signals["token_preserve"][modality].mean(dim=1),
                    conflict[modality],
                ],
                dim=-1,
            )
            signal = torch.cat(
                [
                    original_summary[modality],
                    erased_summary[modality],
                    completed_summary[modality],
                    stats,
                ],
                dim=-1,
            )
            values.append(self.value_heads[modality](signal))
            logits.append(self.weight_heads[modality](signal))

        values = torch.stack(values, dim=1)
        logits = torch.cat(logits, dim=-1)
        weights = torch.softmax(logits, dim=-1)
        fused = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        preds = self.predictor(fused)

        return {
            "sentiment_preds": preds,
            "fusion_feature": fused,
            "fusion_weights": weights,
            "conflict": torch.stack([conflict[m] for m in MODALITIES], dim=-1),
        }

    @staticmethod
    def _estimate_conflict(summaries: Dict[str, Tensor]) -> Dict[str, Tensor]:
        conflict = {}
        for modality in MODALITIES:
            others = [m for m in MODALITIES if m != modality]
            scores = []
            for other in others:
                cosine = F.cosine_similarity(summaries[modality], summaries[other], dim=-1)
                scores.append(1.0 - cosine)
            conflict[modality] = torch.stack(scores, dim=0).mean(dim=0)
        return conflict

