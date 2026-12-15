import argparse
import math
from pathlib import Path


def boolean(value):
    if value.lower() in {"true", "yes", "1", "on"}:
        return True
    if value.lower() in {"false", "no", "0", "off"}:
        return False
    raise argparse.ArgumentTypeError("Use True/False or 1/0")


def add_extra_options(parser, *, evaluation=False):
    if not evaluation:
        parser.add_argument(
            "--pretrained", type=boolean, default=True, help="Initialize ResNet-18 from ImageNet"
        )
        schedule = parser.add_argument_group("Learning rate schedule")
        schedule.add_argument("--lr_policy", default="linear", choices=["linear", "step"])
        schedule.add_argument(
            "--lr_decay_iters", type=int, default=None, help="Step interval, defaults to max_epochs // 3"
        )

    run = parser.add_argument_group("Run options")
    run.add_argument("--seed", type=int, default=None)
    run.add_argument(
        "--data_root", default=None, help="Override the directory containing A, B, label, list"
    )
    run.add_argument(
        "--label_mode", choices=["255", "1"], default="255", help="Foreground value in raw masks"
    )
    run.add_argument("--save_predictions", action="store_true", help="Save binary PNG masks")
    run.add_argument("--print_models", type=boolean, nargs="?", const=True, default=False)
    if evaluation:
        run.add_argument("--checkpoint_name", default="best_ckpt.pt", help="File name or full path")
    else:
        run.add_argument("--split_test", default="test")
        run.add_argument(
            "--resume", action="store_true", default=False, help="Continue from last_ckpt.pt"
        )
        run.add_argument("--train_only", action="store_true", help="Skip the automatic test")
        run.add_argument(
            "--vis_interval", type=int, default=200, help="Save every N batches, 0 disables previews"
        )


def validate_args(parser, args, *, evaluation):
    if (
        not args.project_name
        or args.project_name in {".", ".."}
        or Path(args.project_name).name != args.project_name
    ):
        parser.error("--project_name must be a single directory name")
    if args.batch_size < 1 or args.num_workers < 0 or args.img_size < 64 or args.img_size % 32:
        parser.error("Check batch_size and num_workers. img_size must be >= 64 and divisible by 32")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    args.checkpoint_dir = Path(args.checkpoint_root) / args.project_name
    args.vis_dir = Path(args.vis_root) / args.project_name
    if evaluation:
        args.pretrained = False
        return args

    if args.resume and args.pretrain:
        parser.error("Choose --resume or --pretrain")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.max_epochs <= 0 or args.vis_interval < 0:
        parser.error("Check lr, max_epochs and vis_interval")
    if args.lr_decay_iters is not None and args.lr_decay_iters < 1:
        parser.error("--lr_decay_iters must be positive")
    return args
