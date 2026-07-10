from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


@dataclass
class DQTEConfig:
    """Configuration for the dual-resolution quality-aware temporal encoder."""

    seq_len: int = 50
    text_dim: int = 768
    audio_dim: int = 5
    vision_dim: int = 20
    hidden_dim: int = 128
    token_len: int = 8
    quality_dim: int = 4
    intra_layers: int = 2
    cross_layers: int = 1
    heads: int = 4
    dropout: float = 0.1
    eps: float = 1e-6


def _ensure_nonempty_valid(valid_mask: Tensor) -> Tensor:
    """Avoid all-masked rows in attention while preserving real masks elsewhere."""

    valid_mask = valid_mask.bool()
    empty_rows = ~valid_mask.any(dim=1)
    if empty_rows.any():
        valid_mask = valid_mask.clone()
        valid_mask[empty_rows, 0] = True
    return valid_mask


def _masked_standardize(values: Tensor, valid_mask: Tensor, eps: float) -> Tensor:
    valid = valid_mask.float()
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (values * valid).sum(dim=1, keepdim=True) / denom
    var = ((values - mean).pow(2) * valid).sum(dim=1, keepdim=True) / denom
    normalized = (values - mean) / torch.sqrt(var + eps)
    return normalized * valid


class QualityFeatureBuilder(nn.Module):
    """Build lightweight per-step quality/degradation descriptors from features."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor, valid_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if valid_mask is None:
            norm = torch.linalg.vector_norm(x, dim=-1)
            valid_mask = norm > self.eps
        else:
            valid_mask = valid_mask.bool()
            norm = torch.linalg.vector_norm(x, dim=-1)

        delta = torch.zeros_like(norm)
        if x.size(1) > 1:
            delta[:, 1:] = torch.linalg.vector_norm(x[:, 1:] - x[:, :-1], dim=-1)

        norm_z = _masked_standardize(torch.log1p(norm), valid_mask, self.eps)
        delta_z = _masked_standardize(torch.log1p(delta), valid_mask, self.eps)

        low_signal = torch.sigmoid(-norm_z) * valid_mask.float()
        quality = torch.stack(
            [valid_mask.float(), low_signal, norm_z, delta_z],
            dim=-1,
        )
        return quality, valid_mask


class ModalityTemporalEncoder(nn.Module):
    """Project one modality and preserve the 50-step temporal resolution."""

    def __init__(
        self,
        input_dim: int,
        config: DQTEConfig,
        modality_index: int,
    ):
        super().__init__()
        self.seq_len = config.seq_len
        self.input_proj = nn.Linear(input_dim, config.hidden_dim)
        self.quality_proj = nn.Linear(config.quality_dim, config.hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, config.seq_len, config.hidden_dim))
        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_dim))
        self.input_norm = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

        if config.intra_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.heads,
                dim_feedforward=config.hidden_dim * 4,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer,
                num_layers=config.intra_layers,
                enable_nested_tensor=False,
            )
        else:
            self.encoder = None

        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.modality_embedding, std=0.02 + modality_index * 0.0)

    def forward(self, x: Tensor, quality: Tensor, valid_mask: Tensor) -> Tensor:
        self._check_sequence_length(x)
        h = self.input_proj(x) + self.quality_proj(quality)
        h = h + self.pos_embedding[:, : x.size(1)] + self.modality_embedding
        h = self.dropout(self.input_norm(h))

        if self.encoder is not None:
            safe_valid = _ensure_nonempty_valid(valid_mask)
            h = self.encoder(h, src_key_padding_mask=~safe_valid)

        return h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

    def _check_sequence_length(self, x: Tensor) -> None:
        if x.size(1) > self.seq_len:
            raise ValueError(f"Input sequence length {x.size(1)} exceeds configured seq_len {self.seq_len}.")


class CrossModalContextLayer(nn.Module):
    """Inject light cross-modal context without collapsing modality-specific streams."""

    def __init__(self, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        target: Tensor,
        context: Tensor,
        target_valid: Tensor,
        context_valid: Tensor,
    ) -> Tensor:
        safe_context_valid = _ensure_nonempty_valid(context_valid)
        attn_out, _ = self.attn(
            query=self.q_norm(target),
            key=self.kv_norm(context),
            value=self.kv_norm(context),
            key_padding_mask=~safe_context_valid,
            need_weights=False,
        )
        h = self.attn_norm(target + self.dropout(attn_out))
        h = self.ffn_norm(h + self.dropout(self.ffn(h)))
        return h.masked_fill(~target_valid.unsqueeze(-1), 0.0)


class TemporalTokenizer(nn.Module):
    """Convert a fine-grained sequence into learnable temporal summary tokens."""

    def __init__(self, hidden_dim: int, token_len: int, heads: int, dropout: float):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, token_len, hidden_dim))
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.key_norm = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, x: Tensor, valid_mask: Tensor, return_attn: bool = True) -> Tuple[Tensor, Optional[Tensor]]:
        batch_size = x.size(0)
        queries = self.queries.expand(batch_size, -1, -1)
        safe_valid = _ensure_nonempty_valid(valid_mask)
        tokens, attn = self.attn(
            query=self.query_norm(queries),
            key=self.key_norm(x),
            value=self.key_norm(x),
            key_padding_mask=~safe_valid,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        tokens = self.out_norm(queries + self.dropout(tokens))
        tokens = self.ffn_norm(tokens + self.dropout(self.ffn(tokens)))
        return tokens, attn


class DualResolutionQualityAwareTemporalEncoder(nn.Module):
    """DQTE encoder for AAMM.

    The encoder intentionally produces both fine-grained temporal states and
    compact temporal tokens so module one and the RECAP-style H-CAG module can
    share the same representation base.
    """

    def __init__(self, config: Optional[DQTEConfig] = None):
        super().__init__()
        self.config = config or DQTEConfig()
        self.quality_builder = QualityFeatureBuilder(eps=self.config.eps)

        input_dims = {
            "text": self.config.text_dim,
            "audio": self.config.audio_dim,
            "vision": self.config.vision_dim,
        }
        self.encoders = nn.ModuleDict(
            {
                modality: ModalityTemporalEncoder(input_dim, self.config, idx)
                for idx, (modality, input_dim) in enumerate(input_dims.items())
            }
        )
        self.cross_layers = nn.ModuleList(
            [
                CrossModalContextLayer(self.config.hidden_dim, self.config.heads, self.config.dropout)
                for _ in range(self.config.cross_layers)
            ]
        )
        self.cross_gates = nn.ParameterDict(
            {modality: nn.Parameter(torch.tensor(-2.0)) for modality in MODALITIES}
        )
        self.tokenizers = nn.ModuleDict(
            {
                modality: TemporalTokenizer(
                    self.config.hidden_dim,
                    self.config.token_len,
                    self.config.heads,
                    self.config.dropout,
                )
                for modality in MODALITIES
            }
        )

    def forward(
        self,
        text: Tensor,
        audio: Tensor,
        vision: Tensor,
        text_bert: Optional[Tensor] = None,
        return_attn: bool = True,
    ) -> Dict[str, Dict[str, Tensor]]:
        inputs = {
            "text": text.float(),
            "audio": audio.float(),
            "vision": vision.float(),
        }
        self._validate_inputs(inputs)

        valid_masks = self._build_valid_masks(inputs, text_bert)
        quality = {}
        fine = {}
        for modality in MODALITIES:
            quality[modality], valid_masks[modality] = self.quality_builder(
                inputs[modality],
                valid_masks[modality],
            )
            fine[modality] = self.encoders[modality](
                inputs[modality],
                quality[modality],
                valid_masks[modality],
            )

        fine = self._apply_cross_modal_context(fine, valid_masks)
        tokens, token_attn = self.tokenize(fine, valid_masks, return_attn=return_attn)

        output: Dict[str, Dict[str, Tensor]] = {
            "fine": fine,
            "token": tokens,
            "quality": quality,
            "valid_masks": valid_masks,
        }
        if return_attn:
            output["token_attn"] = token_attn
        return output

    def tokenize(
        self,
        fine: Dict[str, Tensor],
        valid_masks: Dict[str, Tensor],
        return_attn: bool = True,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        tokens = {}
        attn = {}
        for modality in MODALITIES:
            tokens[modality], weights = self.tokenizers[modality](
                fine[modality],
                valid_masks[modality],
                return_attn=return_attn,
            )
            if return_attn and weights is not None:
                attn[modality] = weights
        return tokens, attn

    def _apply_cross_modal_context(
        self,
        fine: Dict[str, Tensor],
        valid_masks: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        for layer in self.cross_layers:
            updated = {}
            for modality in MODALITIES:
                others = [name for name in MODALITIES if name != modality]
                context = torch.cat([fine[name] for name in others], dim=1)
                context_valid = torch.cat([valid_masks[name] for name in others], dim=1)
                contextual = layer(
                    fine[modality],
                    context,
                    valid_masks[modality],
                    context_valid,
                )
                gate = torch.sigmoid(self.cross_gates[modality])
                updated[modality] = fine[modality] + gate * (contextual - fine[modality])
                updated[modality] = updated[modality].masked_fill(
                    ~valid_masks[modality].unsqueeze(-1),
                    0.0,
                )
            fine = updated
        return fine

    def _build_valid_masks(
        self,
        inputs: Dict[str, Tensor],
        text_bert: Optional[Tensor],
    ) -> Dict[str, Tensor]:
        valid_masks = {
            "audio": torch.linalg.vector_norm(inputs["audio"], dim=-1) > self.config.eps,
            "vision": torch.linalg.vector_norm(inputs["vision"], dim=-1) > self.config.eps,
        }
        if text_bert is not None:
            if text_bert.dim() == 3:
                valid_masks["text"] = text_bert[:, 1, :].to(device=inputs["text"].device).bool()
            elif text_bert.dim() == 2:
                valid_masks["text"] = text_bert.to(device=inputs["text"].device).bool()
            else:
                raise ValueError("text_bert must have shape [B, 3, T] or [B, T].")
        else:
            valid_masks["text"] = torch.linalg.vector_norm(inputs["text"], dim=-1) > self.config.eps
        for modality, mask in valid_masks.items():
            if mask.shape != inputs[modality].shape[:2]:
                raise ValueError(
                    f"{modality} valid mask shape {tuple(mask.shape)} does not match "
                    f"input shape {tuple(inputs[modality].shape[:2])}."
                )
        return valid_masks

    def _validate_inputs(self, inputs: Dict[str, Tensor]) -> None:
        expected_dims = {
            "text": self.config.text_dim,
            "audio": self.config.audio_dim,
            "vision": self.config.vision_dim,
        }
        batch_size = None
        for modality, x in inputs.items():
            if x.dim() != 3:
                raise ValueError(f"{modality} must have shape [B, T, D], got {tuple(x.shape)}.")
            if x.size(-1) != expected_dims[modality]:
                raise ValueError(
                    f"{modality} feature dim must be {expected_dims[modality]}, got {x.size(-1)}."
                )
            if x.size(1) > self.config.seq_len:
                raise ValueError(
                    f"{modality} sequence length {x.size(1)} exceeds configured seq_len {self.config.seq_len}."
                )
            if batch_size is None:
                batch_size = x.size(0)
            elif x.size(0) != batch_size:
                raise ValueError("All modalities must have the same batch size.")


def build_encoder(config: Optional[DQTEConfig] = None) -> DualResolutionQualityAwareTemporalEncoder:
    return DualResolutionQualityAwareTemporalEncoder(config)
