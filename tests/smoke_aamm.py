from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import load_config
from core.dataset import MMDataLoader
from core.losses import AAMMLoss
from core.utils import move_to_device, setup_seed
from models.aamm import build_model


def main() -> None:
    args = load_config(str(ROOT / "configs" / "train_mosi.yaml"))
    args["base"]["batch_size"] = 2
    args["base"]["num_workers"] = 0
    args["model"]["encoder"]["intra_layers"] = 1
    args["model"]["encoder"]["cross_layers"] = 1
    args["model"]["module2"]["depth"] = 1
    setup_seed(args["base"]["seed"])

    device = torch.device("cpu")
    loader = MMDataLoader(args)["train"]
    batch = next(iter(loader))
    batch = move_to_device(batch, device)

    for ablation in ("encoder_fusion", "module1_fusion", "full"):
        mode_args = copy.deepcopy(args)
        mode_args["model"]["ablation"] = ablation

        model = build_model(mode_args).to(device)
        loss_fn = AAMMLoss(mode_args)
        out = model(batch)
        loss_dict = loss_fn(out, batch)
        loss_dict["loss"].backward()

        assert out["sentiment_preds"].shape == (2, 1)
        assert torch.isfinite(out["sentiment_preds"]).all()
        assert torch.isfinite(loss_dict["loss"]).all()
        assert out["active_modules"]["module1"] == (ablation != "encoder_fusion")
        assert out["active_modules"]["module2"] == (ablation == "full")
        for modality in ("text", "audio", "vision"):
            assert out["encoder"]["fine"][modality].shape == (2, 50, 128)
            assert out["erased_tokens"][modality].shape == (2, 8, 128)
            assert out["module2"]["completed"][modality].shape == (2, 8, 128)
            if ablation == "full":
                assert out["module2"]["emotion_queries"][modality].shape == (2, 8, 128)
                assert out["module2"]["fusion_completed"][modality].shape == (2, 8, 128)
                assert out["module2"]["fusion_alphas"][modality].shape == (2, 8)
                assert out["module2"]["cross_gates"][modality].shape == (2, 8)
                assert out["module2"]["retrieval_confidence"][modality].shape == (2, 8)
                assert torch.isfinite(out["module2"]["emotion_queries"][modality]).all()
                assert torch.isfinite(out["module2"]["fusion_completed"][modality]).all()
                assert torch.isfinite(out["module2"]["fusion_alphas"][modality]).all()
                assert torch.isfinite(out["module2"]["cross_gates"][modality]).all()
                assert torch.isfinite(out["module2"]["retrieval_confidence"][modality]).all()
        print(f"AAMM smoke test passed: {ablation}")


if __name__ == "__main__":
    main()
