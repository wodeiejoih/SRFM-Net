"""Paired data augmentation adapted from STADE-CDNet."""

import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from torchvision import transforms


def to_tensor_and_norm(imgs, labels):
    # to tensor
    imgs = [TF.to_tensor(img) for img in imgs]
    labels = [torch.from_numpy(np.array(img, np.uint8)).unsqueeze(dim=0) for img in labels]

    imgs = [TF.normalize(img, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) for img in imgs]
    return imgs, labels


class CDDataAugmentation:
    def __init__(self, img_size, is_train):
        self.size = img_size
        self.training = is_train
        self.jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3)

    def __call__(self, a, b, mask):
        images = [a, b, mask]
        modes = [Image.Resampling.BICUBIC, Image.Resampling.BICUBIC, Image.Resampling.NEAREST]
        size = self.size
        if any(img.size != (size, size) for img in images):
            images = [img.resize((size, size), mode) for img, mode in zip(images, modes)]
        if self.training:
            if random.random() > 0.5:
                images = [TF.hflip(img) for img in images]
            if random.random() > 0.5:
                images = [TF.vflip(img) for img in images]
            scaled = round(size * (1 + random.random() * (1.2 - 1)))
            left = random.randrange(scaled - size + 1)
            top = random.randrange(scaled - size + 1)
            box = (left, top, left + size, top + size)
            images = [img.resize((scaled, scaled), mode).crop(box) for img, mode in zip(images, modes)]
            if random.random() > 0:
                blur = ImageFilter.GaussianBlur(radius=random.random())
                images[:2] = [img.filter(blur) for img in images[:2]]
            images[:2] = [self.jitter(img) for img in images[:2]]
        (a, b), (mask,) = to_tensor_and_norm(images[:2], images[2:])
        return a, b, mask
