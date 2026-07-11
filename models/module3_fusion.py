from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


class AffectiveTokenPooler(nn.Module):
    """Pool temporal tokens with affective and reliability signals."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(hidden_dim + 4),
            nn.Linear(hidden_dim + 4, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, tokens: Tensor, signals: Tensor) -> tuple[Tensor, Tensor]:
        missing = signals[..., 0]
        preserve = signals[..., 1]
        aff = signals[..., 2]
        miss = signals[..., 3]
        logits = self.score(torch.cat([tokens, signals], dim=-1)).squeeze(-1)
        logits = logits + 0.75 * aff + 0.25 * preserve - 0.5 * missing - 0.25 * miss
        weights = torch.softmax(logits, dim=1)
        summary = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)
        return summary, weights


class ReliabilityConflictFusionModule(nn.Module):
    """Module 3: reliability- and conflict-aware multimodal fusion."""

    def __init__(
        self,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        reliability_prior_scale: float = 0.75,
        fusion_temperature: float = 0.85,
        text_logit_prior: float = 0.15,
        audio_logit_prior: float = -0.05,
        vision_logit_prior: float = -0.05,
    ):
        super().__init__()
        self.reliability_prior_scale = float(reliability_prior_scale)
        self.fusion_temperature = float(fusion_temperature)
        self.signal_dim = hidden_dim * 3 + 6
        self.poolers = nn.ModuleDict(
            {modality: AffectiveTokenPooler(hidden_dim, dropout) for modality in MODALITIES}
        )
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
        self.aux_class_heads = nn.ModuleDict(
            {
                "class_5": self._build_aux_class_head(hidden_dim, 5, dropout),
                "class_7": self._build_aux_class_head(hidden_dim, 7, dropout),
            }
        )
        self.register_buffer(
            "modality_logit_prior",
            torch.tensor(
                [text_logit_prior, audio_logit_prior, vision_logit_prior],
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def forward(
        self,
        original_tokens: Dict[str, Tensor],
        erased_tokens: Dict[str, Tensor],
        completed_tokens: Dict[str, Tensor],
        module1: Dict[str, Dict[str, Tensor]],
        token_signals: Dict[str, Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        stacked_signals = self._stack_token_signals(token_signals)
        original_summary = {}
        erased_summary = {}
        completed_summary = {}
        pool_attn = {}
        for modality in MODALITIES:
            original_summary[modality], _ = self.poolers[modality](
                original_tokens[modality],
                stacked_signals[modality],
            )
            erased_summary[modality], _ = self.poolers[modality](
                erased_tokens[modality],
                stacked_signals[modality],
            )
            completed_summary[modality], pool_attn[modality] = self.poolers[modality](
                completed_tokens[modality],
                stacked_signals[modality],
            )
        conflict = self._estimate_conflict(completed_summary)

        values = []
        logits = []
        reliabilities = []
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
            reliability = self._estimate_reliability(stats)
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
            logit = self.weight_heads[modality](signal).squeeze(-1)
            logit = logit + self.reliability_prior_scale * torch.log(reliability.clamp_min(1e-4))
            logits.append(logit)
            reliabilities.append(reliability)

        values = torch.stack(values, dim=1)
        logits = torch.stack(logits, dim=-1)
        logit_prior = self.modality_logit_prior.to(device=logits.device, dtype=logits.dtype)
        temperature = max(self.fusion_temperature, 1e-4)
        logits = (logits + logit_prior.unsqueeze(0)) / temperature
        weights = torch.softmax(logits, dim=-1)
        fused = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        preds = self.predictor(fused)
        aux_logits = {name: head(fused) for name, head in self.aux_class_heads.items()}

        return {
            "sentiment_preds": preds,
            "aux_logits": aux_logits,
            "fusion_feature": fused,
            "fusion_weights": weights,
            "fusion_reliability": torch.stack(reliabilities, dim=-1),
            "conflict": torch.stack([conflict[m] for m in MODALITIES], dim=-1),
            "fusion_pool_attn": pool_attn,
        }

    @staticmethod
    def _build_aux_class_head(hidden_dim: int, num_classes: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    @staticmethod
    def _stack_token_signals(token_signals: Dict[str, Dict[str, Tensor]]) -> Dict[str, Tensor]:
        stacked = {}
        for modality in MODALITIES:
            missing = token_signals["token_missing"][modality]
            preserve = token_signals["token_preserve"][modality]
            aff = token_signals["token_aff"][modality]
            miss = token_signals["token_miss"][modality]
            stacked[modality] = torch.stack([missing, preserve, aff, miss], dim=-1)
        return stacked

    @staticmethod
    def _estimate_reliability(stats: Tensor) -> Tensor:
        gate = stats[:, 0]
        aff = stats[:, 1]
        missing = stats[:, 3]
        preserve = stats[:, 4]
        conflict = stats[:, 5]
        conflict_reliability = (1.0 - 0.5 * conflict).clamp(0.0, 1.0)
        reliability = (
            0.35 * gate
            + 0.25 * preserve
            + 0.2 * aff
            + 0.2 * conflict_reliability
            - 0.15 * missing
        )
        return reliability.clamp(1e-4, 1.0)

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
