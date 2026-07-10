import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


__all__ = ["MMDataset", "MMDataLoader"]


class MMDataset(Dataset):
    """MMSA-style CMU-MOSI dataset wrapper used by AAMM."""

    def __init__(self, args: Dict, mode: str = "train"):
        self.args = args
        self.mode = mode
        self.train_mode = args["base"].get("train_mode", "regression")
        self.dataset_name = args["dataset"]["datasetName"]
        self.data_path = self._resolve_path(args["dataset"]["dataPath"])

        if self.dataset_name != "mosi":
            raise ValueError("The current AAMM implementation is wired for CMU-MOSI first.")

        with self.data_path.open("rb") as f:
            data = pickle.load(f)
        split = data[mode]

        self.text = split["text"].astype(np.float32)
        self.text_bert = split["text_bert"].astype(np.int64)
        self.audio = split["audio"].astype(np.float32)
        self.vision = split["vision"].astype(np.float32)
        self.audio[~np.isfinite(self.audio)] = 0
        self.vision[~np.isfinite(self.vision)] = 0
        self.text[~np.isfinite(self.text)] = 0

        label_key = f"{self.train_mode}_labels"
        self.labels = split[label_key].astype(np.float32)
        self.ids = split["id"]
        self.raw_text = split["raw_text"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "text": torch.from_numpy(self.text[index]),
            "text_bert": torch.from_numpy(self.text_bert[index]),
            "audio": torch.from_numpy(self.audio[index]),
            "vision": torch.from_numpy(self.vision[index]),
            "index": torch.tensor(index, dtype=torch.long),
            "id": self.ids[index],
            "raw_text": self.raw_text[index],
            "labels": {
                "M": torch.tensor([self.labels[index]], dtype=torch.float32),
            },
        }

    @staticmethod
    def _resolve_path(path_value: str) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parents[1] / path


def MMDataLoader(args: Dict):
    datasets = {
        split: MMDataset(args, mode=split)
        for split in ("train", "valid", "test")
    }
    return {
        split: DataLoader(
            dataset,
            batch_size=args["base"]["batch_size"],
            num_workers=args["base"].get("num_workers", 0),
            shuffle=(split == "train"),
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }

