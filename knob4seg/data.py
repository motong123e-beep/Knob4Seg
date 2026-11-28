"""Dataset for the JSONL manifests described in data/README.md.

The loader is deliberately minimal: it reads an image, an instruction and the
path of a binary mask. Tokenisation and image preprocessing are part of the
model code and will be released with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

try:  # torch is only needed for training; --dry-run works without it
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    class Dataset:  # type: ignore
        pass


class ManifestDataset(Dataset):
    def __init__(self, manifest: str | Path, root: str | Path):
        self.root = Path(root)
        self.items = []
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        image = Image.open(self.root / item["image"]).convert("RGB")
        paths = item.get("masks") or [item["mask"]]
        masks = [(np.array(Image.open(self.root / p)) > 0).astype(np.uint8) for p in paths]
        return {
            "id": item.get("id", str(index)),
            "image": image,
            "instruction": item["instruction"],
            "mask": masks[0] if len(masks) == 1 else masks,
            "masks": masks,
            "subset": item.get("subset", ""),
        }
