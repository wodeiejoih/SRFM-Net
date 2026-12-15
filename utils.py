"""Devices, repeatable sampling and shared data loaders."""

import random
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_config import dataset_root
from datasets.CD_dataset import CDDataset


def get_device(args):
    ids = [int(part) for part in args.gpu_ids.split(",")]
    if ids == [-1]:
        args.gpu_ids = []
        return torch.device("cpu")
    if min(ids) < 0 or len(set(ids)) != len(ids) or max(ids) >= torch.cuda.device_count():
        raise ValueError(f"Unavailable or repeated CUDA device IDs: {ids}. Use --gpu_ids -1 for CPU.")
    args.gpu_ids = ids
    torch.cuda.set_device(ids[0])
    return torch.device("cuda", ids[0])


def seed_everything(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def get_loader(args, split, is_train=False):
    dataset = CDDataset(
        dataset_root(args.data_name, args.data_root),
        args.img_size,
        split,
        is_train,
        args.shuffle_AB,
        args.label_mode,
    )
    drop = False
    if is_train:
        # The 1x1 pyramid pooling branch uses BatchNorm and needs two samples per replica.
        replicas = max(1, len(args.gpu_ids))

        def valid_batch(count):
            if count < 2:
                return False
            chunk = (count + replicas - 1) // replicas
            return chunk >= 2 and count % chunk != 1

        if not valid_batch(min(len(dataset), args.batch_size)):
            raise ValueError(
                "Training requires at least two samples per active device. Check --batch_size."
            )
        tail = len(dataset) % args.batch_size
        drop = bool(tail and not valid_batch(tail))
        if drop:
            warnings.warn(
                f"Dropping final training batch of {tail} to avoid a single sample on a BN replica."
            )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=is_train,
        num_workers=args.num_workers,
        drop_last=drop,
        pin_memory=bool(args.gpu_ids),
    )


def get_loaders(args):
    return {"train": get_loader(args, args.split, True), "val": get_loader(args, args.split_val)}
