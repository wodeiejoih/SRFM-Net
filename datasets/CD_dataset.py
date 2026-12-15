"""Paired images, binary mask and original sample name."""

import random
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .data_utils import CDDataAugmentation


def load_img_name_list(path):
    names = []
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.partition("#")[0].split()
            if fields:
                name = Path(fields[0])
                if name.anchor or ".." in name.parts:
                    raise ValueError(f"Expected a relative sample name in {path}: {name}")
                names.append(str(name))
    if not names:
        raise ValueError(f"Empty split: {path}")
    return names


class CDDataset(Dataset):
    def __init__(self, root_dir, img_size, split, is_train=False, shuffle_AB=False, label_mode="255"):
        self.root = Path(root_dir)
        self.names = load_img_name_list(self.root / "list" / (split + ".txt"))
        self.augm = CDDataAugmentation(img_size, is_train)
        self.swap = is_train and shuffle_AB
        self.label_mode = label_mode
        for folder in ("A", "B", "label"):
            if not (self.root / folder).is_dir():
                raise FileNotFoundError(self.root / folder)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        label_path = self.root / "label" / name
        if label_path.suffix.lower() in {".jpg", ".jpeg"}:
            label_path = label_path.with_suffix(".png")
        with Image.open(self.root / "A" / name) as first, Image.open(self.root / "B" / name) as second:
            a, b = first.convert("RGB"), second.convert("RGB")
        with Image.open(label_path) as img:
            mask = np.asarray(img)
            if mask.ndim == 3:
                mask = mask[..., 0]
            if self.label_mode == "255":
                mask = mask // 255
            if mask.min() < 0 or mask.max() > 1:
                raise ValueError(f"Expected a binary mask after conversion: {label_path}")
            label = Image.fromarray(mask.astype(np.uint8))
        if a.size != b.size or a.size != label.size:
            raise ValueError(f"Unpaired image sizes for {name}: {a.size}, {b.size}, {label.size}")
        a, b, label = self.augm(a, b, label)
        if self.swap and random.random() < 0.5:
            a, b = b, a
        return {"name": name, "A": a, "B": b, "L": label}
