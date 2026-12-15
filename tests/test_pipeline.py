"""CPU-only integration tests with tiny temporary datasets and no weight downloads."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import eval_zl
from main_zl import main, parse_args
from models.losses import build_loss
from models.networks import build_optimizer, define_G
from models.trainer import CDTrainer


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_defaults(self):
        args = parse_args([])
        self.assertEqual(
            (args.data_name, args.batch_size, args.img_size, args.max_epochs), ("CDD", 8, 256, 200)
        )
        self.assertEqual((args.optimizer, args.lr, args.loss), ("sgd", 0.01, "ce"))
        self.assertEqual(args.net_G, "abs_upernet")
        self.assertEqual(args.project_name, "SRFM-Net-Baseline-CDD")
        self.assertEqual(parse_args([], evaluation=True).net_G, args.net_G)

    def test_model_and_optimizer(self):
        args = parse_args(["--pretrained", "False"])
        args.gpu_ids = []
        model = define_G(args, torch.device("cpu"))
        optimizer, _ = build_optimizer(model, args)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 13711170)
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.0005)
        self.assertEqual(
            {id(p) for p in optimizer.param_groups[0]["params"]}, {id(p) for p in model.parameters()}
        )
        model.eval()
        a, b = torch.randn(2, 3, 64, 96), torch.randn(2, 3, 64, 96)
        with torch.no_grad():
            first, second = model.encode(a), model.encode(b)
            self.assertEqual(
                [tuple(x.shape[1:]) for x in first],
                [(64, 16, 24), (128, 8, 12), (256, 4, 6), (512, 2, 3)],
            )
            expected = model.decoder([torch.abs(x - y) for x, y in zip(first, second)], (64, 96))
            (logits,) = model(a, b)
            self.assertEqual(tuple(logits.shape), (2, 2, 64, 96))
            self.assertTrue(torch.equal(logits, expected))
            self.assertTrue(torch.equal(logits, model(b, a)[0]))

    def test_loss_options(self):
        target = torch.tensor([[[[0, 1], [1, 0]]]], dtype=torch.uint8)
        for name in ("ce", "fl", "bce", "dice", "miou", "mmiou"):
            criterion = build_loss(name, [{"L": target}], torch.device("cpu"))
            logits = torch.randn(1, 2, 2, 2, requires_grad=True)
            loss = criterion(logits, target)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_resume_and_automatic_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("A", "B", "label", "list"):
                (root / name).mkdir()
            for i in range(4):
                mask = np.zeros((64, 64), np.uint8)
                mask[8:24, 8 + i : 32] = 255
                Image.fromarray(np.roll(mask, 10, axis=0)).save(root / "A" / f"{i}.png")
                Image.fromarray(mask).save(root / "B" / f"{i}.png")
                Image.fromarray(mask).save(root / "label" / f"{i}.png")
            for split, names in {"train": "0.png\n1.png\n", "val": "2.png", "test": "3.png"}.items():
                (root / "list" / f"{split}.txt").write_text(names, encoding="utf-8")

            common = [
                "--data_root",
                tmp,
                "--project_name",
                "tiny",
                "--gpu_ids",
                "-1",
                "--img_size",
                "64",
                "--num_workers",
                "0",
                "--batch_size",
                "2",
                "--checkpoint_root",
                str(root / "checkpoints"),
                "--vis_root",
                str(root / "vis"),
                "--output_folder",
                str(root / "predictions"),
                "--save_predictions",
                "--seed",
                "42",
            ]
            train = common + ["--pretrained", "False", "--max_epochs", "2"]
            folder = root / "checkpoints" / "tiny"
            original_save = CDTrainer._save

            def interrupt(trainer, epoch):
                original_save(trainer, epoch)
                raise InterruptedError

            with self.assertRaises(InterruptedError), patch.object(CDTrainer, "_save", interrupt):
                main(train)
            self.assertFalse((folder / "scores_dict.npy").exists())
            with self.assertRaises(FileExistsError):
                main(train)
            main(train + ["--resume"])
            last = torch.load(folder / "last_ckpt.pt", map_location="cpu", weights_only=True)
            vals = np.load(folder / "val_acc.npy")
            self.assertEqual(len(vals), 2)
            self.assertEqual(last["epoch_id"], 1)
            self.assertEqual(last["exp_lr_scheduler_G_state_dict"]["last_epoch"], 2)
            self.assertEqual(last["best_epoch_id"], int(vals.argmax()))
            self.assertEqual(last["best_val_acc"], vals.max())
            self.assertEqual(len(np.load(folder / "train_acc.npy")), 2)
            self.assertTrue((root / "predictions" / "tiny" / "3.png").is_file())
            self.assertEqual(len(list((root / "vis" / "tiny").glob("*.jpg"))), 4)
            result = json.loads((folder / "test_results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["samples"], 1)
            self.assertTrue(result["checkpoint"].endswith("best_ckpt.pt"))
            self.assertEqual(result["scores"], eval_zl.main(common))


if __name__ == "__main__":
    unittest.main()
