"""Text logs and four-row previews shared by training and evaluation."""

from datetime import datetime

import torch
from torchvision.utils import save_image


def logger(path):
    def write(text):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    return write


def score_text(scores):
    return " ".join(f"{key}: {value:.5f}" for key, value in scores.items())


def preview(path, batch, prediction):
    n = min(8, len(prediction))
    first, second = [(batch[key][:n] + 1) / 2 for key in ("A", "B")]
    masks = torch.cat([prediction[:n, None].cpu(), batch["L"][:n]]).float()
    rows = torch.cat([first, second, masks.expand(-1, 3, -1, -1)])
    save_image(rows, path, nrow=n, padding=0)
