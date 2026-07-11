from __future__ import annotations

from dataclasses import fields
from typing import Dict, Optional

import torch
from torch import Tensor, nn

from .encoder import DQTEConfig, DualResolutionQualityAwareTemporalEncoder
from .module1_erasing import AffectiveInformationErasingModule
from .module2_completion import HCAGCompletionModule
from .module3_fusion import ReliabilityConflictFusionModule


MODALITIES = ("text", "audio", "vision")
ABLATION_ALIASES = {
    "full": "full",
    "aamm": "full",
    "encoder_fusion": "encoder_fusion",
    "encoder+fusion": "encoder_fusion",
    "encoder-fusion": "encoder_fusion",
    "module1_fusion": "module1_fusion",
    "encoder_module1_fusion": "module1_fusion",
    "encoder+module1+fusion": "module1_fusion",
    "encoder-module1-fusion": "module1_fusion",
}


def _config_from_dict(config_dict: Dict) -> DQTEConfig:
    valid_keys = {field.name for field in fields(DQTEConfig)}
    return DQTEConfig(**{key: value for key, value in config_dict.items() if key in valid_keys})


class AAMM(nn.Module):
    """End-to-end AAMM framework.

    Encoder -> Module 1 erasing -> Module 2 H-CAG-like completion ->
    Module 3 reliability/conflict fusion -> sentiment prediction.
    """

    def __init__(self, args: Dict):
        super().__init__()
        self.args = args
        self.ablation = self._resolve_ablation(args["model"].get("ablation", "full"))
        self.use_module1 = self.ablation in {"module1_fusion", "full"}
        self.use_module2 = self.ablation == "full"

        encoder_cfg = _config_from_dict(args["model"]["encoder"])
        hidden_dim = encoder_cfg.hidden_dim

        module1_cfg = args["model"].get("module1", {})
        module2_cfg = args["model"].get("module2", {})
        module3_cfg = args["model"].get("module3", {})

        self.encoder = DualResolutionQualityAwareTemporalEncoder(encoder_cfg)
        self.module1 = (
            AffectiveInformationErasingModule(
                hidden_dim=hidden_dim,
                quality_dim=encoder_cfg.quality_dim,
                segment_scales=module1_cfg.get("segment_scales", (1, 2, 5, 10)),
                dropout=module1_cfg.get("dropout", 0.1),
                grl_alpha=module1_cfg.get("grl_alpha", 1.0),
                erase_strength=module1_cfg.get("erase_strength", 1.0),
            )
            if self.use_module1
            else None
        )
        self.module2 = (
            HCAGCompletionModule(
                hidden_dim=hidden_dim,
                hcag_scales=module2_cfg.get("hcag_scales", (1, 2, 4)),
                depth=module2_cfg.get("depth", 2),
                heads=module2_cfg.get("heads", 4),
                dropout=module2_cfg.get("dropout", 0.1),
                gate_support_margin=module2_cfg.get("gate_support_margin", 0.1),
            )
            if self.use_module2
            else None
        )
        self.module3 = ReliabilityConflictFusionModule(
            hidden_dim=hidden_dim,
            dropout=module3_cfg.get("dropout", 0.1),
            reliability_prior_scale=module3_cfg.get("reliability_prior_scale", 0.75),
            fusion_temperature=module3_cfg.get("fusion_temperature", 0.85),
            text_logit_prior=module3_cfg.get("text_logit_prior", 0.15),
            audio_logit_prior=module3_cfg.get("audio_logit_prior", -0.05),
            vision_logit_prior=module3_cfg.get("vision_logit_prior", -0.05),
        )

    def forward(
        self,
        batch: Optional[Dict[str, Tensor]] = None,
        *,
        text: Optional[Tensor] = None,
        audio: Optional[Tensor] = None,
        vision: Optional[Tensor] = None,
        text_bert: Optional[Tensor] = None,
    ) -> Dict:
        if batch is not None:
            text = batch["text"]
            audio = batch["audio"]
            vision = batch["vision"]
            text_bert = batch.get("text_bert")
        if text is None or audio is None or vision is None:
            raise ValueError("AAMM.forward requires text, audio, and vision inputs.")

        encoder_out = self.encoder(
            text=text,
            audio=audio,
            vision=vision,
            text_bert=text_bert,
            return_attn=True,
        )

        if self.use_module1:
            module1_out = self.module1(
                encoder_out["fine"],
                encoder_out["quality"],
                encoder_out["valid_masks"],
            )
            erased_tokens, erased_token_attn = self.encoder.tokenize(
                module1_out["erased"],
                encoder_out["valid_masks"],
                return_attn=True,
            )
            token_signals = self._build_token_signals(module1_out, erased_token_attn)
            completion_token_attn = erased_token_attn
        else:
            module1_out = self._build_neutral_module1_out(encoder_out)
            erased_tokens = encoder_out["token"]
            token_signals = self._build_neutral_token_signals(encoder_out["token"])
            completion_token_attn = encoder_out.get("token_attn")

        if self.use_module2:
            module2_out = self.module2(
                original_tokens=encoder_out["token"],
                erased_tokens=erased_tokens,
                token_missing=token_signals["token_missing"],
                token_preserve=token_signals["token_preserve"],
                token_aff=token_signals["token_aff"],
                token_miss=token_signals["token_miss"],
                token_attn=completion_token_attn,
            )
        else:
            module2_out = self._build_identity_module2_out(
                original_tokens=encoder_out["token"],
                passthrough_tokens=erased_tokens,
                token_signals=token_signals,
            )

        module3_out = self.module3(
            original_tokens=encoder_out["token"],
            erased_tokens=erased_tokens,
            completed_tokens=module2_out["completed"],
            module1=module1_out,
            token_signals=token_signals,
        )

        return {
            **module3_out,
            "encoder": encoder_out,
            "module1": module1_out,
            "erased_tokens": erased_tokens,
            "module2": module2_out,
            "token_signals": token_signals,
            "active_modules": {
                "module1": self.use_module1,
                "module2": self.use_module2,
            },
            "ablation": self.ablation,
        }

    @staticmethod
    def _resolve_ablation(mode: str) -> str:
        key = str(mode).strip().lower()
        if key not in ABLATION_ALIASES:
            valid = ", ".join(sorted({"encoder_fusion", "module1_fusion", "full"}))
            raise ValueError(f"Unknown AAMM ablation mode '{mode}'. Valid modes: {valid}.")
        return ABLATION_ALIASES[key]

    @staticmethod
    def _pool_to_tokens(attn: Tensor, signal: Tensor) -> Tensor:
        return torch.bmm(attn, signal.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)

    def _build_token_signals(self, module1_out: Dict, token_attn: Dict[str, Tensor]) -> Dict[str, Dict[str, Tensor]]:
        token_gate = {}
        token_missing = {}
        token_preserve = {}
        token_aff = {}
        token_miss = {}
        for modality in MODALITIES:
            gate = self._pool_to_tokens(token_attn[modality], module1_out["gates"][modality])
            preserve = self._pool_to_tokens(token_attn[modality], module1_out["preserve_masks"][modality])
            aff = self._pool_to_tokens(token_attn[modality], module1_out["aff_scores"][modality])
            miss = self._pool_to_tokens(token_attn[modality], module1_out["miss_scores"][modality])
            token_gate[modality] = gate
            token_missing[modality] = (1.0 - gate).clamp(0.0, 1.0)
            token_preserve[modality] = preserve
            token_aff[modality] = aff
            token_miss[modality] = miss
        return {
            "token_gate": token_gate,
            "token_missing": token_missing,
            "token_preserve": token_preserve,
            "token_aff": token_aff,
            "token_miss": token_miss,
        }

    @staticmethod
    def _build_neutral_module1_out(encoder_out: Dict) -> Dict[str, Dict[str, Tensor]]:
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
            fine = encoder_out["fine"][modality]
            valid = encoder_out["valid_masks"][modality].float()
            batch_size, seq_len, hidden_dim = fine.shape
            zeros_bt = fine.new_zeros(batch_size, seq_len)
            zeros_bh = fine.new_zeros(batch_size, seq_len, hidden_dim)
            zeros_pred = fine.new_zeros(batch_size, 1)

            erased[modality] = fine
            gates[modality] = valid
            erase_masks[modality] = zeros_bt
            preserve_masks[modality] = zeros_bt
            aff_scores[modality] = zeros_bt
            miss_scores[modality] = zeros_bt
            aff_z[modality] = zeros_bh
            miss_z[modality] = zeros_bh
            aff_preds[modality] = zeros_pred
            miss_preds[modality] = zeros_pred
            erase_preds[modality] = zeros_pred
            scale_weights[modality] = fine.new_ones(batch_size, seq_len, 1)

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

    @staticmethod
    def _build_neutral_token_signals(tokens: Dict[str, Tensor]) -> Dict[str, Dict[str, Tensor]]:
        token_gate = {}
        token_missing = {}
        token_preserve = {}
        token_aff = {}
        token_miss = {}
        for modality in MODALITIES:
            token_shape = tokens[modality].shape[:2]
            token_gate[modality] = tokens[modality].new_ones(token_shape)
            token_missing[modality] = tokens[modality].new_zeros(token_shape)
            token_preserve[modality] = tokens[modality].new_zeros(token_shape)
            token_aff[modality] = tokens[modality].new_zeros(token_shape)
            token_miss[modality] = tokens[modality].new_zeros(token_shape)
        return {
            "token_gate": token_gate,
            "token_missing": token_missing,
            "token_preserve": token_preserve,
            "token_aff": token_aff,
            "token_miss": token_miss,
        }

    @staticmethod
    def _build_identity_module2_out(
        original_tokens: Dict[str, Tensor],
        passthrough_tokens: Dict[str, Tensor],
        token_signals: Dict[str, Dict[str, Tensor]],
    ) -> Dict[str, Dict[str, Tensor]]:
        effective_missing = {
            modality: token_signals["token_missing"][modality].new_zeros(
                token_signals["token_missing"][modality].shape
            )
            for modality in MODALITIES
        }
        return {
            "generated": passthrough_tokens,
            "completed": passthrough_tokens,
            "effective_missing": effective_missing,
            "target_tokens": original_tokens,
        }


def build_model(args: Dict) -> AAMM:
    return AAMM(args)
