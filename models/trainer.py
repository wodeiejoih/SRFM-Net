"""Validation-mF1 model selection, training and epoch-boundary resume."""

import json
from pathlib import Path

import numpy as np

from data_config import dataset_root
from misc.logger_tool import logger

from .checkpoint import (
    load_checkpoint,
    random_state,
    restore_random_state,
    save_checkpoint,
)
from .evaluator import run_epoch
from .losses import build_loss
from .networks import build_optimizer, define_G, unwrap


def training_config(args):
    fields = (
        "net_G",
        "data_name",
        "split",
        "split_val",
        "img_size",
        "batch_size",
        "label_mode",
        "shuffle_AB",
        "optimizer",
        "lr",
        "lr_policy",
        "lr_decay_iters",
        "max_epochs",
        "loss",
    )
    return {
        **{name: getattr(args, name) for name in fields},
        "data_root": str(dataset_root(args.data_name, args.data_root).resolve()),
    }


class CDTrainer:
    def __init__(self, args, dataloaders, device):
        self.args, self.loaders, self.device = args, dataloaders, device
        self.folder = args.checkpoint_dir
        self.last = self.folder / "last_ckpt.pt"
        self.best = self.folder / "best_ckpt.pt"
        if args.resume:
            for path in (self.last, self.best):
                if not path.is_file():
                    raise FileNotFoundError(path)
        elif self.folder.exists() and any(self.folder.iterdir()):
            raise FileExistsError(f"{self.folder} is not empty. Change --project_name or use --resume.")
        self.model = define_G(args, device, from_checkpoint=bool(args.resume or args.pretrain))
        self.optimizer, self.scheduler = build_optimizer(self.model, args)
        self.config = training_config(args)
        self.start = 0
        self.best_score, self.best_epoch = -1.0, -1
        self.history = {"train": [], "val": []}
        if args.pretrain:
            load_checkpoint(Path(args.pretrain), self.model)
        self.criterion = build_loss(args.loss, dataloaders["train"], device)
        if args.resume:
            self._resume()
        self.folder.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            with (self.folder / "config.json").open("x", encoding="utf-8") as stream:
                json.dump(vars(args), stream, default=str, ensure_ascii=False, indent=2)
        if args.vis_interval:
            args.vis_dir.mkdir(parents=True, exist_ok=True)
        self.log = logger(self.folder / "log.txt")
        self.log(f"{args.project_name} on {device}, epoch_id={self.start}, config={self.config}")
        if args.print_models:
            print(self.model)
        for group in self.optimizer.param_groups:
            self.log(
                f"{group.get('group_name', 'parameters')}: tensors={len(group['params'])}, "
                f"numel={sum(p.numel() for p in group['params'])}, weight_decay={group['weight_decay']}"
            )

    def _resume(self):
        saved = load_checkpoint(self.last, self.model)
        if "training_config" in saved:
            changed = [k for k, v in self.config.items() if saved["training_config"].get(k) != v]
            if changed:
                raise ValueError(f"Resume configuration mismatch: {changed}")
        self.start = int(saved["epoch_id"]) + 1
        self.optimizer.load_state_dict(saved["optimizer_G_state_dict"])
        self.scheduler.load_state_dict(saved["exp_lr_scheduler_G_state_dict"])
        if "history" in saved:
            self.history = saved["history"]
        else:
            for stage in self.history:
                path = self.folder / f"{stage}_acc.npy"
                self.history[stage] = np.load(path)[: self.start].tolist()
        if any(len(curve) != self.start for curve in self.history.values()):
            raise ValueError("History length does not match last_ckpt.pt")
        self.best_epoch = int(np.argmax(self.history["val"]))
        self.best_score = self.history["val"][self.best_epoch]
        if "rng" in saved:
            restore_random_state(saved["rng"], self.device)

    def _save(self, epoch):
        score = self.history["val"][-1]
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_epoch = score, epoch
        state = {
            "epoch_id": epoch,
            "best_val_acc": self.best_score,
            "best_epoch_id": self.best_epoch,
            "model_G_state_dict": unwrap(self.model).state_dict(),
            "optimizer_G_state_dict": self.optimizer.state_dict(),
            "exp_lr_scheduler_G_state_dict": self.scheduler.state_dict(),
            "history": self.history,
            "training_config": self.config,
            "rng": random_state(self.device),
        }
        if improved:
            save_checkpoint(self.best, state)
        save_checkpoint(self.last, state)
        for stage, curve in self.history.items():
            np.save(self.folder / f"{stage}_acc.npy", curve)
        self.log(
            f"Saved epoch_id={epoch}, best_val_mF1={self.best_score:.6f} at epoch_id={self.best_epoch}"
        )

    def train_models(self):
        for epoch in range(self.start, self.args.max_epochs):
            self.log(
                f"Epoch {epoch + 1}/{self.args.max_epochs} lr={self.optimizer.param_groups[0]['lr']:.9g}"
            )
            for stage in ("train", "val"):
                scores = run_epoch(
                    self.args,
                    self.model,
                    self.loaders[stage],
                    self.device,
                    stage,
                    self.log,
                    epoch=epoch,
                    criterion=self.criterion,
                    optimizer=self.optimizer if stage == "train" else None,
                )
                self.history[stage].append(scores["mf1"])
                if stage == "train":
                    self.scheduler.step()
            self._save(epoch)
        self.log("Training complete")
