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
        self.w_keep = weights.get("module1_keep", 0.2)
        self.w_erase_adv = weights.get("module1_erase_adv", 0.05)
        self.w_sparse = weights.get("sparse", 0.01)
        self.w_smooth = weights.get("smooth", 0.01)
        self.w_orth = weights.get("orth", 0.01)
        self.w_completion = weights.get("completion", 0.1)
        self.w_gate_consistency = weights.get("gate_consistency", 0.0)
        self.w_gate_budget = weights.get("gate_budget", 0.0)
        self.gate_budget_value = weights.get("gate_budget_value", 0.65)

    def forward(self, out: Dict, batch: Dict) -> Dict[str, Tensor]:
        labels = batch["labels"]["M"]
        preds = out["sentiment_preds"]
        task = F.mse_loss(preds, labels)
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
        else:
            completion = zero

        total = (
            self.w_task * task
            + self.w_keep * module1_keep
            + self.w_erase_adv * erase_adv
            + self.w_sparse * sparse
            + self.w_smooth * smooth
            + self.w_orth * orth
            + self.w_completion * completion
            + self.w_gate_consistency * gate_consistency
            + self.w_gate_budget * gate_budget
        )
        return {
            "loss": total,
            "task": task.detach(),
            "module1_keep": module1_keep.detach(),
            "erase_adv": erase_adv.detach(),
            "sparse": sparse.detach(),
            "smooth": smooth.detach(),
            "orth": orth.detach(),
            "completion": completion.detach(),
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
