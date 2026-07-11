from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


def _stack_signals(
    token_missing: Dict[str, Tensor],
    token_preserve: Dict[str, Tensor],
    token_aff: Optional[Dict[str, Tensor]],
    token_miss: Optional[Dict[str, Tensor]],
    modality: str,
) -> Tensor:
    missing = token_missing[modality]
    preserve = token_preserve[modality]
    aff = token_aff[modality] if token_aff is not None else torch.zeros_like(missing)
    miss = token_miss[modality] if token_miss is not None else torch.zeros_like(missing)
    return torch.stack([missing, preserve, aff, miss], dim=-1)


def _weighted_summary(x: Tensor, weight: Tensor) -> Tensor:
    denom = weight.sum(dim=1, keepdim=True)
    fallback = denom <= 1e-6
    if fallback.any():
        weight = torch.where(fallback, torch.ones_like(weight), weight)
        denom = weight.sum(dim=1, keepdim=True)
    return (x * weight.unsqueeze(-1)).sum(dim=1) / denom.clamp_min(1e-6)


class BidirectionalAffectiveStructureEncoder(nn.Module):
    """Infer latent affective structure from left and right local context."""

    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ):
        super().__init__()
        self.missing_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.signal_proj = nn.Linear(4, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        gru_hidden = max(1, hidden_dim // 2)
        self.bi_context = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.bi_proj = nn.Linear(gru_hidden * 2, hidden_dim)
        self.bi_norm = nn.LayerNorm(hidden_dim)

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
            self.structure_encoder = nn.TransformerEncoder(
                layer,
                num_layers=depth,
                enable_nested_tensor=False,
            )
        else:
            self.structure_encoder = None

        self.dropout = nn.Dropout(dropout)
        self.structure_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, erased_tokens: Tensor, signals: Tensor) -> Tensor:
        missing = signals[..., 0].unsqueeze(-1)
        h = erased_tokens + self.signal_proj(signals) + missing * self.missing_token
        h = self.input_norm(h)

        bi_context, _ = self.bi_context(h)
        h = self.bi_norm(h + self.dropout(self.bi_proj(bi_context)))
        if self.structure_encoder is not None:
            h = self.structure_encoder(h)
        return self.structure_head(h)


class CrossModalAffectiveCompletionGenerator(nn.Module):
    """Retrieve cross-modal evidence with temporal-position and reliability bias."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
        gate_support_margin: float = 0.1,
    ):
        super().__init__()
        self.gate_support_margin = float(gate_support_margin)
        self.query_proj = nn.Linear(hidden_dim * 2 + 4, hidden_dim)
        self.source_proj = nn.ModuleDict(
            {modality: nn.Linear(hidden_dim + 4, hidden_dim * 2) for modality in MODALITIES}
        )
        self.source_embeddings = nn.ParameterDict(
            {modality: nn.Parameter(torch.zeros(1, 1, hidden_dim)) for modality in MODALITIES}
        )
        self.position_scale = nn.Parameter(torch.tensor(2.0))
        self.reliability_scale = nn.Parameter(torch.tensor(1.0))

        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 4),
            nn.Linear(hidden_dim * 3 + 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 5),
            nn.Linear(hidden_dim * 3 + 5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.gate_head[-1].bias, -1.0)
        for embedding in self.source_embeddings.values():
            nn.init.trunc_normal_(embedding, std=0.02)

    def forward(
        self,
        target_modality: str,
        erased_tokens: Dict[str, Tensor],
        structures: Dict[str, Tensor],
        signals: Dict[str, Tensor],
        token_centers: Dict[str, Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        target_tokens = erased_tokens[target_modality]
        target_signal = signals[target_modality]
        query_input = torch.cat([target_tokens, structures[target_modality], target_signal], dim=-1)
        query = self.query_proj(query_input)

        keys = []
        values = []
        reliabilities = []
        centers = []
        for source_modality in MODALITIES:
            if source_modality == target_modality:
                continue
            source_signal = signals[source_modality]
            source_tokens = erased_tokens[source_modality] + self.source_embeddings[source_modality]
            key_value = self.source_proj[source_modality](
                torch.cat([source_tokens, source_signal], dim=-1)
            )
            key, value = key_value.chunk(2, dim=-1)

            source_missing = source_signal[..., 0]
            source_preserve = source_signal[..., 1]
            source_aff = source_signal[..., 2]
            effective_source_missing = (source_missing * (1.0 - source_preserve)).clamp(0.0, 1.0)
            reliability = (1.0 - effective_source_missing) * (0.5 + 0.5 * source_preserve.clamp(0.0, 1.0))
            reliability = (0.75 * reliability + 0.25 * source_aff).clamp(1e-4, 1.0)

            keys.append(key)
            values.append(value)
            reliabilities.append(reliability)
            centers.append(token_centers[source_modality])

        key = torch.cat(keys, dim=1)
        value = torch.cat(values, dim=1)
        reliability = torch.cat(reliabilities, dim=1)
        source_centers = torch.cat(centers, dim=1)

        scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(query.size(-1))
        distance = torch.abs(
            token_centers[target_modality].unsqueeze(-1) - source_centers.unsqueeze(1)
        )
        scores = scores - F.softplus(self.position_scale) * distance
        scores = scores + F.softplus(self.reliability_scale) * torch.log(reliability.unsqueeze(1))

        attn = torch.softmax(scores, dim=-1)
        cross_evidence = torch.bmm(attn, value)
        support = torch.bmm(attn, reliability.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)

        candidate_input = torch.cat(
            [target_tokens, structures[target_modality], cross_evidence, target_signal],
            dim=-1,
        )
        candidate = self.decoder(candidate_input)
        gate_input = torch.cat([candidate_input, support.unsqueeze(-1)], dim=-1)
        raw_gate = torch.sigmoid(self.gate_head(gate_input)).squeeze(-1)
        support_ceiling = (support + self.gate_support_margin).clamp(0.0, 1.0)
        reliability_gate = raw_gate * support_ceiling
        generated = (
            reliability_gate.unsqueeze(-1) * candidate
            + (1.0 - reliability_gate).unsqueeze(-1) * target_tokens
        )
        return generated, reliability_gate, support, attn


class HCAGCompletionModule(nn.Module):
    """Module 2: bidirectional affective predictive cross-modal completion.

    The class name is kept for checkpoint/config compatibility. Internally the
    module first predicts latent affective structures from bidirectional
    intra-modal context, then uses those structures as queries to retrieve
    reliable evidence from the other modalities.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        hcag_scales: Iterable[int] = (1, 2, 4),
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        gate_support_margin: float = 0.1,
    ):
        super().__init__()
        del hcag_scales
        self.structure_encoders = nn.ModuleDict(
            {
                modality: BidirectionalAffectiveStructureEncoder(hidden_dim, depth, heads, dropout)
                for modality in MODALITIES
            }
        )
        self.completion_generators = nn.ModuleDict(
            {
                modality: CrossModalAffectiveCompletionGenerator(
                    hidden_dim,
                    dropout,
                    gate_support_margin=gate_support_margin,
                )
                for modality in MODALITIES
            }
        )
        self.structure_predictors = nn.ModuleDict(
            {modality: self._make_predictor(hidden_dim, dropout) for modality in MODALITIES}
        )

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
        original_tokens: Dict[str, Tensor],
        erased_tokens: Dict[str, Tensor],
        token_missing: Dict[str, Tensor],
        token_preserve: Dict[str, Tensor],
        token_aff: Optional[Dict[str, Tensor]] = None,
        token_miss: Optional[Dict[str, Tensor]] = None,
        token_attn: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Dict[str, Tensor]]:
        signals = {
            modality: _stack_signals(token_missing, token_preserve, token_aff, token_miss, modality)
            for modality in MODALITIES
        }
        token_centers = self._build_token_centers(token_attn, erased_tokens)

        structures = {
            modality: self.structure_encoders[modality](erased_tokens[modality], signals[modality])
            for modality in MODALITIES
        }

        generated = {}
        completed = {}
        effective_missing = {}
        reliability_gates = {}
        source_support = {}
        retrieval_attn = {}
        structure_preds = {}

        for modality in MODALITIES:
            missing = (token_missing[modality] * (1.0 - token_preserve[modality])).clamp(0.0, 1.0)
            gen, gate, support, attn = self.completion_generators[modality](
                modality,
                erased_tokens,
                structures,
                signals,
                token_centers,
            )
            comp = (1.0 - missing).unsqueeze(-1) * erased_tokens[modality] + missing.unsqueeze(-1) * gen

            generated[modality] = gen
            completed[modality] = comp
            effective_missing[modality] = missing
            reliability_gates[modality] = gate
            source_support[modality] = support
            retrieval_attn[modality] = attn

            structure_summary = _weighted_summary(structures[modality], missing)
            structure_preds[modality] = self.structure_predictors[modality](structure_summary)

        return {
            "generated": generated,
            "completed": completed,
            "effective_missing": effective_missing,
            "target_tokens": original_tokens,
            "structures": structures,
            "structure_preds": structure_preds,
            "reliability_gates": reliability_gates,
            "source_support": source_support,
            "retrieval_attn": retrieval_attn,
            "token_centers": token_centers,
        }

    @staticmethod
    def _build_token_centers(
        token_attn: Optional[Dict[str, Tensor]],
        tokens: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        centers = {}
        for modality in MODALITIES:
            if token_attn is not None and modality in token_attn:
                attn = token_attn[modality].to(dtype=tokens[modality].dtype, device=tokens[modality].device)
                positions = torch.linspace(
                    0.0,
                    1.0,
                    steps=attn.size(-1),
                    device=attn.device,
                    dtype=attn.dtype,
                )
                centers[modality] = (attn * positions).sum(dim=-1) / attn.sum(dim=-1).clamp_min(1e-6)
            else:
                token_len = tokens[modality].size(1)
                centers[modality] = torch.linspace(
                    0.0,
                    1.0,
                    steps=token_len,
                    device=tokens[modality].device,
                    dtype=tokens[modality].dtype,
                ).unsqueeze(0).expand(tokens[modality].size(0), -1)
        return centers
