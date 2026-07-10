from __future__ import annotations

import pickle
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.encoder import DQTEConfig, DualResolutionQualityAwareTemporalEncoder


def main() -> None:
    data_path = ROOT / "MyDataset" / "CMU-MOSI" / "aligned_50.pkl"
    with data_path.open("rb") as f:
        data = pickle.load(f)

    train = data["train"]
    zero_vision = (abs(train["vision"]).sum(axis=(1, 2)) == 0).nonzero()[0]
    indices = [0, 1, 2]
    if len(zero_vision) > 0:
        indices.append(int(zero_vision[0]))
    else:
        indices.append(3)
    batch_size = len(indices)

    text = torch.from_numpy(train["text"][indices]).float()
    audio = torch.from_numpy(train["audio"][indices]).float()
    vision = torch.from_numpy(train["vision"][indices]).float()
    text_bert = torch.from_numpy(train["text_bert"][indices])

    model = DualResolutionQualityAwareTemporalEncoder(DQTEConfig())
    model.eval()
    with torch.no_grad():
        out = model(text=text, audio=audio, vision=vision, text_bert=text_bert)

    for group in ("fine", "token", "quality", "valid_masks"):
        for modality, value in out[group].items():
            print(f"{group}.{modality}: {tuple(value.shape)}")
            assert torch.isfinite(value.float()).all(), f"Non-finite values in {group}.{modality}"

    assert out["fine"]["text"].shape == (batch_size, 50, 128)
    assert out["fine"]["audio"].shape == (batch_size, 50, 128)
    assert out["fine"]["vision"].shape == (batch_size, 50, 128)
    assert out["token"]["text"].shape == (batch_size, 8, 128)
    assert out["quality"]["text"].shape == (batch_size, 50, 4)
    print("Encoder smoke test passed.")


if __name__ == "__main__":
    main()
