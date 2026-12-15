"""Shared train/validation/test loop and test result export."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import utils
from misc.logger_tool import logger, preview, score_text
from misc.metric_tool import cm2score

from .checkpoint import load_checkpoint
from .networks import define_G


def save_masks(folder, names, prediction):
    for name, mask in zip(names, prediction.byte().cpu().numpy()):
        path = folder / Path(name).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask * 255).save(path)


def run_epoch(args, model, loader, device, stage, log, *, epoch=0, criterion=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    start = perf_counter()
    count = 0
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    confusion = torch.zeros((2, 2), device=device, dtype=torch.long)
    label = "test" if stage == "test" else f"{stage} {epoch + 1}/{args.max_epochs}"

    with torch.set_grad_enabled(training):
        for step, batch in enumerate(tqdm(loader, desc=label, leave=False), 1):
            a, b, target = [batch[k].to(device, non_blocking=True) for k in ("A", "B", "L")]
            if training:
                optimizer.zero_grad(set_to_none=True)
            (logits,) = model(a, b)
            if criterion is not None:
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite {stage} loss at epoch {epoch + 1}, batch {step}"
                    )
                if training:
                    loss.backward()
                    optimizer.step()
                loss_sum += loss.detach() * len(a)

            with torch.no_grad():
                prediction = logits.argmax(1)
                actual = target[:, 0].bool()
                changed = prediction.bool()
                tp = (changed & actual).sum()
                fn = actual.sum() - tp
                fp = changed.sum() - tp
                tn = actual.numel() - tp - fn - fp
                confusion += torch.stack([tn, fp, fn, tp]).reshape(2, 2)
                count += len(a)
                if stage == "test":
                    if args.save_predictions:
                        save_masks(
                            Path(args.output_folder) / args.project_name, batch["name"], prediction
                        )
                elif args.vis_interval and (step - 1) % args.vis_interval == 0:
                    preview(args.vis_dir / f"{stage}_{epoch}_{step}.jpg", batch, prediction)
                if (step - 1) % 200 == 0:
                    message = (
                        f"{label} [{step}/{len(loader)}] {count / (perf_counter() - start):.2f} pairs/s"
                    )
                    if criterion is not None:
                        message += f" loss={loss.item():.6f}"
                    log(message)
    scores = cm2score(confusion.cpu().numpy())
    loss_text = f" loss={loss_sum.item() / count:.6f}" if criterion is not None else ""
    log(f"{label}{loss_text} epoch_mF1={scores['mf1']:.5f}  {score_text(scores)}")
    return scores


def test(args, device, split, checkpoint_name="best_ckpt.pt"):
    directory = args.checkpoint_dir
    path = directory / checkpoint_name
    loader = utils.get_loader(args, split)
    model = define_G(args, device, from_checkpoint=True)
    state = load_checkpoint(path, model)
    directory.mkdir(parents=True, exist_ok=True)
    log = logger(directory / "log_test.txt")
    if args.print_models:
        print(model)
    log(
        f"Testing {path} on {args.data_name}/{split}, {len(loader.dataset)} samples, "
        f"epoch_id={state.get('epoch_id')}, device={device}"
    )
    del state
    scores = run_epoch(args, model, loader, device, "test", log)
    np.save(directory / "scores_dict.npy", scores)
    result = {
        "checkpoint": str(path.resolve()),
        "data_name": args.data_name,
        "split": split,
        "samples": len(loader.dataset),
        "scores": scores,
    }
    (directory / "test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log("Test complete")
    return scores
