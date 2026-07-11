from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


def centered_sliding_average(x: Tensor, kernel_size: int) -> Tensor:
    if kernel_size <= 1:
        return x
    left = (kernel_size - 1) // 2
    right = kernel_size // 2
    x_t = x.transpose(1, 2)
    x_t = F.pad(x_t, (left, right))
    averaged = F.avg_pool1d(x_t, kernel_size=kernel_size, stride=1)
    return averaged.transpose(1, 2)


def sinusoidal_positions(seq_len: int, hidden_dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    position = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_dim, 2, device=device, dtype=dtype)
        * (-math.log(10000.0) / max(1, hidden_dim))
    )
    pe = torch.zeros(seq_len, hidden_dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(position * div_term)
    if hidden_dim > 1:
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(1)])
    return pe.unsqueeze(0)


class BidirectionalEmotionQueryPredictor(nn.Module):
    """Predict a missing-position emotion query from both left and right context."""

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
        self.signal_proj = nn.Linear(4, hidden_dim)

        if depth > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.context_encoder = nn.TransformerEncoder(
                layer,
                num_layers=depth,
                enable_nested_tensor=False,
            )
        else:
            self.context_encoder = nn.Identity()

        self.query_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_generator = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sentiment_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        erased_tokens: Tensor,
        missing: Tensor,
        preserve: Tensor,
        token_aff: Tensor,
        token_miss: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        contexts: List[Tensor] = []
        for scale, mlp in zip(self.scales, self.scale_mlps):
            contexts.append(mlp(centered_sliding_average(erased_tokens, scale)))
        weights = torch.softmax(self.scale_logits, dim=0)
        context = sum(weight * item for weight, item in zip(weights, contexts))

        signals = torch.stack([missing, preserve, token_aff, token_miss], dim=-1)
        positions = sinusoidal_positions(
            erased_tokens.size(1),
            erased_tokens.size(-1),
            erased_tokens.device,
            erased_tokens.dtype,
        )
        h = erased_tokens + context + self.signal_proj(signals) + positions
        h = self.context_encoder(h)

        emotion_query = self.query_head(h)
        self_candidate = self.self_generator(torch.cat([erased_tokens, h, emotion_query], dim=-1))
        emotion_pred = self.sentiment_head(emotion_query)
        return emotion_query, self_candidate, emotion_pred


class HCAGCompletionModule(nn.Module):
    """Module 2: emotion-structure-driven cross-modal token completion.

    The module first predicts a bidirectional emotion query for the missing
    positions, retrieves temporally aligned evidence from the other modalities,
    and then uses a reliability gate to decide how much cross-modal evidence
    should overwrite the self-context completion candidate.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        hcag_scales: Iterable[int] = (1, 2, 4),
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        alignment_strength: float = 1.0,
        reliability_strength: float = 1.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alignment_strength = alignment_strength
        self.reliability_strength = reliability_strength
        self.attn_scale = hidden_dim ** -0.5

        self.query_predictors = nn.ModuleDict(
            {
                modality: BidirectionalEmotionQueryPredictor(
                    hidden_dim,
                    hcag_scales,
                    depth,
                    heads,
                    dropout,
                )
                for modality in MODALITIES
            }
        )
        self.query_proj = nn.ModuleDict(
            {modality: nn.Linear(hidden_dim, hidden_dim) for modality in MODALITIES}
        )
        self.key_proj = nn.ModuleDict(
            {modality: nn.Linear(hidden_dim, hidden_dim) for modality in MODALITIES}
        )
        self.value_proj = nn.ModuleDict(
            {modality: nn.Linear(hidden_dim, hidden_dim) for modality in MODALITIES}
        )
        self.cross_proj = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for modality in MODALITIES
            }
        )
        self.reliability_gates = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(hidden_dim * 4 + 4),
                    nn.Linear(hidden_dim * 4 + 4, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for modality in MODALITIES
            }
        )
        self.output_heads = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(hidden_dim * 3),
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for modality in MODALITIES
            }
        )
        self.fusion_residual_gates = nn.ParameterDict(
            {modality: nn.Parameter(torch.tensor(-3.0)) for modality in MODALITIES}
        )

        for gate in self.reliability_gates.values():
            nn.init.constant_(gate[-1].bias, -1.0)

    def forward(
        self,
        original_tokens: Dict[str, Tensor],
        erased_tokens: Dict[str, Tensor],
        token_missing: Dict[str, Tensor],
        token_preserve: Dict[str, Tensor],
        token_aff: Optional[Dict[str, Tensor]] = None,
        token_miss: Optional[Dict[str, Tensor]] = None,
        token_attn: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Dict[str, Tensor]]:
        token_aff = self._default_signal(token_aff, erased_tokens)
        token_miss = self._default_signal(token_miss, erased_tokens)

        generated = {}
        completed = {}
        fusion_completed = {}
        fusion_alphas = {}
        effective_missing = {}
        emotion_queries = {}
        self_generated = {}
        emotion_preds = {}

        for modality in MODALITIES:
            missing = (token_missing[modality] * (1.0 - token_preserve[modality])).clamp(0.0, 1.0)
            effective_missing[modality] = missing
            query, self_candidate, emotion_pred = self.query_predictors[modality](
                erased_tokens[modality],
                missing,
                token_preserve[modality],
                token_aff[modality],
                token_miss[modality],
            )
            emotion_queries[modality] = query
            self_generated[modality] = self_candidate
            emotion_preds[modality] = emotion_pred

        source_reliability = {
            modality: self._source_reliability(
                effective_missing[modality],
                token_preserve[modality],
                token_aff[modality],
            )
            for modality in MODALITIES
        }

        cross_context = {}
        cross_gates = {}
        retrieval_confidence = {}
        retrieval_attention = {}
        alignment_confidence = {}
        source_confidence = {}

        for modality in MODALITIES:
            retrieved, diagnostics = self._retrieve_cross_modal(
                target_modality=modality,
                emotion_query=emotion_queries[modality],
                erased_tokens=erased_tokens,
                source_reliability=source_reliability,
                token_attn=token_attn,
            )
            cross = self.cross_proj[modality](retrieved)
            confidence = diagnostics["retrieval_confidence"]
            gate_inputs = torch.cat(
                [
                    erased_tokens[modality],
                    self_generated[modality],
                    cross,
                    emotion_queries[modality],
                    effective_missing[modality].unsqueeze(-1),
                    token_preserve[modality].unsqueeze(-1),
                    token_aff[modality].unsqueeze(-1),
                    confidence.unsqueeze(-1),
                ],
                dim=-1,
            )
            raw_cross_gate = torch.sigmoid(self.reliability_gates[modality](gate_inputs))
            cross_gate = raw_cross_gate * confidence.unsqueeze(-1)
            candidate = (1.0 - cross_gate) * self_generated[modality] + cross_gate * cross
            gen = self.output_heads[modality](
                torch.cat([candidate, emotion_queries[modality], cross], dim=-1)
            )
            missing = effective_missing[modality].unsqueeze(-1)
            comp = (1.0 - missing) * erased_tokens[modality] + missing * gen
            alpha = torch.sigmoid(self.fusion_residual_gates[modality])
            fusion_comp = erased_tokens[modality] + alpha * (comp - erased_tokens[modality])

            generated[modality] = gen
            completed[modality] = comp
            fusion_completed[modality] = fusion_comp
            fusion_alphas[modality] = alpha.expand(comp.shape[:2])
            cross_context[modality] = cross
            cross_gates[modality] = cross_gate.squeeze(-1)
            retrieval_confidence[modality] = confidence
            retrieval_attention[modality] = diagnostics["attention"]
            alignment_confidence[modality] = diagnostics["alignment_confidence"]
            source_confidence[modality] = diagnostics["source_confidence"]

        return {
            "generated": generated,
            "completed": completed,
            "fusion_completed": fusion_completed,
            "fusion_alphas": fusion_alphas,
            "effective_missing": effective_missing,
            "target_tokens": original_tokens,
            "emotion_queries": emotion_queries,
            "self_generated": self_generated,
            "cross_context": cross_context,
            "cross_gates": cross_gates,
            "retrieval_confidence": retrieval_confidence,
            "retrieval_attention": retrieval_attention,
            "alignment_confidence": alignment_confidence,
            "source_confidence": source_confidence,
            "emotion_preds": emotion_preds,
        }

    @staticmethod
    def _default_signal(
        signal: Optional[Dict[str, Tensor]],
        tokens: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        if signal is not None:
            return signal
        return {
            modality: tokens[modality].new_zeros(tokens[modality].shape[:2])
            for modality in MODALITIES
        }

    @staticmethod
    def _source_reliability(missing: Tensor, preserve: Tensor, token_aff: Tensor) -> Tensor:
        observed = 1.0 - missing
        reliability = 0.55 * observed + 0.25 * preserve + 0.20 * token_aff
        return reliability.clamp(1e-4, 1.0)

    def _retrieve_cross_modal(
        self,
        target_modality: str,
        emotion_query: Tensor,
        erased_tokens: Dict[str, Tensor],
        source_reliability: Dict[str, Tensor],
        token_attn: Optional[Dict[str, Tensor]],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        batch_size, target_len, _ = emotion_query.shape
        q = self.query_proj[target_modality](emotion_query)

        scores = []
        values = []
        alignments = []
        reliabilities = []
        for source in MODALITIES:
            if source == target_modality:
                continue
            key = self.key_proj[source](erased_tokens[source])
            value = self.value_proj[source](erased_tokens[source])
            content_score = torch.bmm(q, key.transpose(1, 2)) * self.attn_scale

            alignment = self._position_alignment(
                target_modality,
                source,
                token_attn,
                batch_size,
                target_len,
                erased_tokens[source].size(1),
                q.device,
                q.dtype,
            )
            alignment_norm = alignment / alignment.amax(dim=-1, keepdim=True).clamp_min(1e-6)
            reliability = source_reliability[source].unsqueeze(1).expand_as(content_score)
            score = (
                content_score
                + self.alignment_strength * torch.log(alignment_norm.clamp_min(1e-6))
                + self.reliability_strength * torch.log(reliability.clamp_min(1e-4))
            )
            scores.append(score)
            values.append(value)
            alignments.append(alignment_norm)
            reliabilities.append(reliability)

        score_all = torch.cat(scores, dim=-1)
        value_all = torch.cat(values, dim=1)
        alignment_all = torch.cat(alignments, dim=-1)
        reliability_all = torch.cat(reliabilities, dim=-1)

        attention = torch.softmax(score_all, dim=-1)
        retrieved = torch.bmm(attention, value_all)
        alignment_confidence = (attention * alignment_all).sum(dim=-1).clamp(0.0, 1.0)
        source_confidence = (attention * reliability_all).sum(dim=-1).clamp(0.0, 1.0)
        entropy = -(attention * torch.log(attention.clamp_min(1e-8))).sum(dim=-1)
        entropy_confidence = 1.0 - entropy / math.log(max(2, attention.size(-1)))
        entropy_confidence = entropy_confidence.clamp(0.0, 1.0)
        retrieval_confidence = (
            alignment_confidence + source_confidence + entropy_confidence
        ).div(3.0).clamp(0.0, 1.0)

        return retrieved, {
            "attention": attention,
            "alignment_confidence": alignment_confidence,
            "source_confidence": source_confidence,
            "retrieval_confidence": retrieval_confidence,
        }

    @staticmethod
    def _position_alignment(
        target_modality: str,
        source_modality: str,
        token_attn: Optional[Dict[str, Tensor]],
        batch_size: int,
        target_len: int,
        source_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if token_attn is not None and target_modality in token_attn and source_modality in token_attn:
            target_attn = token_attn[target_modality].to(device=device, dtype=dtype)
            source_attn = token_attn[source_modality].to(device=device, dtype=dtype)
            return torch.bmm(target_attn, source_attn.transpose(1, 2)).clamp_min(1e-6)

        target_pos = torch.arange(target_len, device=device, dtype=dtype).unsqueeze(1)
        source_pos = torch.arange(source_len, device=device, dtype=dtype).unsqueeze(0)
        distance = torch.abs(target_pos - source_pos)
        scale = max(1.0, float(max(target_len, source_len)) / 4.0)
        prior = torch.exp(-distance / scale).unsqueeze(0)
        return prior.expand(batch_size, -1, -1).clamp_min(1e-6)
