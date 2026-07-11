from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn


MODALITIES = ("text", "audio", "vision")


def _zero_like_loss(reference: Tensor) -> Tensor:
    return reference.sum() * 0.0


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    mask = mask.float()
    while mask.dim() < value.dim():
        mask = mask.unsqueeze(-1)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


class AAMMLoss(nn.Module):
    """Joint objective for the current AAMM framework version."""

    def __init__(self, args: Dict):
        super().__init__()
        weights = args.get("loss", {})
        self.w_task = weights.get("task", 1.0)
        self.w_encoder_aux = weights.get("encoder_aux", 0.0)
        self.w_intensity_calibration = weights.get("intensity_calibration", 0.0)
        self.w_class_5 = weights.get("class_5", 0.0)
        self.w_class_7 = weights.get("class_7", 0.0)
        self.w_keep = weights.get("module1_keep", 0.2)
        self.w_erase_adv = weights.get("module1_erase_adv", 0.05)
        self.w_sparse = weights.get("sparse", 0.01)
        self.w_smooth = weights.get("smooth", 0.01)
        self.w_orth = weights.get("orth", 0.01)
        self.w_completion = weights.get("completion", 0.1)
        self.w_module2_structure = weights.get("module2_structure", 0.0)
        self.w_module2_contrast = weights.get("module2_contrast", 0.0)
        self.w_module2_gate = weights.get("module2_gate", 0.0)
        self.module2_contrast_temperature = weights.get("module2_contrast_temperature", 0.07)
        self.w_gate_consistency = weights.get("gate_consistency", 0.0)
        self.w_gate_budget = weights.get("gate_budget", 0.0)
        self.gate_budget_value = weights.get("gate_budget_value", 0.65)

    def forward(self, out: Dict, batch: Dict) -> Dict[str, Tensor]:
        labels = batch["labels"]["M"]
        preds = out["sentiment_preds"]
        task = F.mse_loss(preds, labels)
        encoder_aux = self._encoder_aux_loss(out["encoder"], labels)
        intensity_calibration = self._intensity_calibration_loss(preds, labels)
        aux_logits = out.get("aux_logits", {})
        class_5 = self._classification_loss(aux_logits.get("class_5"), labels, num_classes=5)
        class_7 = self._classification_loss(aux_logits.get("class_7"), labels, num_classes=7)
        zero = _zero_like_loss(preds)
        active_modules = out.get("active_modules", {"module1": True, "module2": True})

        if active_modules.get("module1", True):
            module1_keep = self._module1_keep_loss(out["module1"], labels)
            erase_adv = self._module1_erase_adv_loss(out["module1"], labels)
            sparse = self._sparse_loss(out["module1"], out["encoder"]["valid_masks"])
            smooth = self._smooth_loss(out["module1"], out["encoder"]["valid_masks"])
            orth = self._orth_loss(out["module1"], out["encoder"]["valid_masks"])
            gate_consistency = self._gate_consistency_loss(out["module1"], out["encoder"]["valid_masks"])
            gate_budget = self._gate_budget_loss(out["module1"], out["encoder"]["valid_masks"], self.gate_budget_value)
        else:
            module1_keep = zero
            erase_adv = zero
            sparse = zero
            smooth = zero
            orth = zero
            gate_consistency = zero
            gate_budget = zero

        if active_modules.get("module2", True):
            completion = self._completion_loss(out["module2"], out["token_signals"])
            module2_structure = self._module2_structure_loss(out["module2"], labels)
            module2_contrast = self._module2_contrast_loss(
                out["module2"],
                temperature=self.module2_contrast_temperature,
            )
            module2_gate = self._module2_gate_loss(out["module2"])
        else:
            completion = zero
            module2_structure = zero
            module2_contrast = zero
            module2_gate = zero

        total = (
            self.w_task * task
            + self.w_encoder_aux * encoder_aux
            + self.w_intensity_calibration * intensity_calibration
            + self.w_class_5 * class_5
            + self.w_class_7 * class_7
            + self.w_keep * module1_keep
            + self.w_erase_adv * erase_adv
            + self.w_sparse * sparse
            + self.w_smooth * smooth
            + self.w_orth * orth
            + self.w_completion * completion
            + self.w_module2_structure * module2_structure
            + self.w_module2_contrast * module2_contrast
            + self.w_module2_gate * module2_gate
            + self.w_gate_consistency * gate_consistency
            + self.w_gate_budget * gate_budget
        )
        return {
            "loss": total,
            "task": task.detach(),
            "encoder_aux": encoder_aux.detach(),
            "intensity_calibration": intensity_calibration.detach(),
            "class_5": class_5.detach(),
            "class_7": class_7.detach(),
            "module1_keep": module1_keep.detach(),
            "erase_adv": erase_adv.detach(),
            "sparse": sparse.detach(),
            "smooth": smooth.detach(),
            "orth": orth.detach(),
            "completion": completion.detach(),
            "module2_structure": module2_structure.detach(),
            "module2_contrast": module2_contrast.detach(),
            "module2_gate": module2_gate.detach(),
            "gate_consistency": gate_consistency.detach(),
            "gate_budget": gate_budget.detach(),
        }

    @staticmethod
    def _module1_keep_loss(module1: Dict, labels: Tensor) -> Tensor:
        losses = []
        for modality in MODALITIES:
            losses.append(F.mse_loss(module1["aff_preds"][modality], labels))
            losses.append(F.mse_loss(module1["miss_preds"][modality], labels))
        return torch.stack(losses).mean()

    @staticmethod
    def _encoder_aux_loss(encoder: Dict, labels: Tensor) -> Tensor:
        preds = encoder.get("aux_preds", {})
        if not preds:
            return _zero_like_loss(labels)
        losses = [F.mse_loss(pred, labels) for pred in preds.values()]
        return torch.stack(losses).mean()

    @staticmethod
    def _intensity_calibration_loss(preds: Tensor, labels: Tensor) -> Tensor:
        pred = preds.view(-1)
        target = labels.view(-1).detach()
        if pred.numel() <= 1:
            return _zero_like_loss(pred)

        pred_mean = pred.mean()
        target_mean = target.mean()
        pred_std = pred.std(unbiased=False)
        target_std = target.std(unbiased=False)
        pred_abs = pred.abs().mean()
        target_abs = target.abs().mean()
        return (
            F.mse_loss(pred_std, target_std)
            + 0.5 * F.mse_loss(pred_abs, target_abs)
            + 0.25 * F.mse_loss(pred_mean, target_mean)
        )

    @staticmethod
    def _classification_loss(
        logits: Tensor | None,
        labels: Tensor,
        num_classes: int,
    ) -> Tensor:
        if logits is None:
            return _zero_like_loss(labels)
        target = labels.view(-1).round()
        if num_classes == 5:
            target = target.clamp(-2, 2).long() + 2
        elif num_classes == 7:
            target = target.clamp(-3, 3).long() + 3
        else:
            raise ValueError(f"Unsupported class count: {num_classes}")

        return F.cross_entropy(logits, target)

    @staticmethod
    def _module1_erase_adv_loss(module1: Dict, labels: Tensor) -> Tensor:
        losses = [F.mse_loss(module1["erase_preds"][modality], labels) for modality in MODALITIES]
        return torch.stack(losses).mean()

    @staticmethod
    def _sparse_loss(module1: Dict, valid_masks: Dict[str, Tensor]) -> Tensor:
        losses = []
        for modality in MODALITIES:
            losses.append(_masked_mean(module1["gates"][modality], valid_masks[modality]))
        return torch.stack(losses).mean()

    @staticmethod
    def _smooth_loss(module1: Dict, valid_masks: Dict[str, Tensor]) -> Tensor:
        losses = []
        for modality in MODALITIES:
            gate = module1["gates"][modality]
            if gate.size(1) <= 1:
                losses.append(_zero_like_loss(gate))
                continue
            pair_valid = valid_masks[modality][:, 1:] & valid_masks[modality][:, :-1]
            losses.append(_masked_mean(torch.abs(gate[:, 1:] - gate[:, :-1]), pair_valid))
        return torch.stack(losses).mean()

    @staticmethod
    def _orth_loss(module1: Dict, valid_masks: Dict[str, Tensor]) -> Tensor:
        losses = []
        for modality in MODALITIES:
            z_aff = F.normalize(module1["aff_z"][modality], dim=-1)
            z_miss = F.normalize(module1["miss_z"][modality], dim=-1)
            cos_sq = (z_aff * z_miss).sum(dim=-1).pow(2)
            losses.append(_masked_mean(cos_sq, valid_masks[modality]))
        return torch.stack(losses).mean()

    @staticmethod
    def _completion_loss(module2: Dict, token_signals: Dict[str, Dict[str, Tensor]]) -> Tensor:
        losses = []
        for modality in MODALITIES:
            completed = module2["completed"][modality]
            target = module2["target_tokens"][modality].detach()
            weight = (
                token_signals["token_missing"][modality]
                * (1.0 - token_signals["token_preserve"][modality])
            ).clamp(0.0, 1.0)
            diff = (completed - target).pow(2).mean(dim=-1)
            losses.append(_masked_mean(diff, weight))
        return torch.stack(losses).mean()

    @staticmethod
    def _module2_structure_loss(module2: Dict, labels: Tensor) -> Tensor:
        losses = []
        for modality in MODALITIES:
            losses.append(F.mse_loss(module2["structure_preds"][modality], labels))
        return torch.stack(losses).mean()

    @staticmethod
    def _module2_contrast_loss(module2: Dict, temperature: float = 0.07) -> Tensor:
        losses = []
        for modality in MODALITIES:
            structure = F.normalize(module2["structures"][modality], dim=-1)
            target = F.normalize(module2["target_tokens"][modality].detach(), dim=-1)
            batch_size, token_len, hidden_dim = structure.shape
            pred_flat = structure.reshape(batch_size * token_len, hidden_dim)
            target_flat = target.reshape(batch_size * token_len, hidden_dim)
            logits = torch.matmul(pred_flat, target_flat.transpose(0, 1)) / max(temperature, 1e-6)
            labels = torch.arange(logits.size(0), device=logits.device)
            contrast = F.cross_entropy(logits, labels, reduction="none").view(batch_size, token_len)
            losses.append(_masked_mean(contrast, module2["effective_missing"][modality]))
        return torch.stack(losses).mean()

    @staticmethod
    def _module2_gate_loss(module2: Dict) -> Tensor:
        losses = []
        for modality in MODALITIES:
            gate = module2["reliability_gates"][modality]
            support = module2["source_support"][modality].detach()
            losses.append(
                _masked_mean(
                    F.mse_loss(gate, support, reduction="none"),
                    module2["effective_missing"][modality],
                )
            )
        return torch.stack(losses).mean()

    @staticmethod
    def _gate_consistency_loss(module1: Dict, valid_masks: Dict[str, Tensor]) -> Tensor:
        losses = []
        for modality in MODALITIES:
            target_gate = torch.maximum(
                module1["aff_scores"][modality],
                module1["miss_scores"][modality],
            ).detach()
            losses.append(
                _masked_mean(
                    F.mse_loss(module1["gates"][modality], target_gate, reduction="none"),
                    valid_masks[modality],
                )
            )
        return torch.stack(losses).mean()

    @staticmethod
    def _gate_budget_loss(module1: Dict, valid_masks: Dict[str, Tensor], budget: float) -> Tensor:
        losses = []
        for modality in MODALITIES:
            gate_mean = _masked_mean(module1["gates"][modality], valid_masks[modality])
            losses.append((gate_mean - budget) ** 2)
        return torch.stack(losses).mean()
