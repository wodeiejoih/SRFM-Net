"""Train the absolute-difference baseline, validate each epoch and test the best checkpoint."""

import argparse

import utils
from models.evaluator import test
from models.trainer import CDTrainer
from options import add_extra_options, boolean, validate_args


def parse_args(argv=None, *, evaluation=False):
    parser = argparse.ArgumentParser(
        description="Baseline evaluation" if evaluation else __doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--gpu_ids", default="0", type=str, help="Use -1 for CPU or 0,1 for multiple GPUs"
    )
    parser.add_argument("--project_name", default="SRFM-Net-Baseline-CDD", type=str)
    parser.add_argument("--checkpoint_root", "--checkpoints_root", default="checkpoints", type=str)
    parser.add_argument("--vis_root", default="vis", type=str)
    parser.add_argument("--output_folder", default="predictions", type=str)

    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--dataset", default="CDDataset", type=str, choices=["CDDataset"])
    parser.add_argument(
        "--data_name", default="CDD", type=str, help="CDD, LEVIR, LEVIR+, WHU, SYSU or DSIFN"
    )
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--split", default="test" if evaluation else "train", type=str)
    parser.add_argument("--shuffle_AB", default=False, type=boolean)
    if not evaluation:
        parser.add_argument("--split_val", default="val", type=str)

    parser.add_argument("--net_G", default="abs_upernet", type=str, choices=["abs_upernet"])
    parser.add_argument("--n_class", default=2, type=int, choices=[2])
    if not evaluation:
        parser.add_argument("--pretrain", default=None, type=str, help="Full model checkpoint path")
        parser.add_argument(
            "--loss", default="ce", type=str, choices=["ce", "bce", "dice", "fl", "miou", "mmiou"]
        )
        parser.add_argument("--optimizer", default="sgd", type=str, choices=["sgd", "adam", "adamw"])
        parser.add_argument("--lr", default=0.01, type=float)
        parser.add_argument("--max_epochs", default=200, type=int)

    add_extra_options(parser, evaluation=evaluation)
    return validate_args(parser, parser.parse_args(argv), evaluation=evaluation)


def train(args, device):
    loaders = utils.get_loaders(args)
    if not args.train_only:
        utils.get_loader(args, args.split_test)
    CDTrainer(args, loaders, device).train_models()


def main(argv=None):
    args = parse_args(argv)
    device = utils.get_device(args)
    utils.seed_everything(args.seed)
    train(args, device)
    if not args.train_only:
        test(args, device, args.split_test)


if __name__ == "__main__":
    main()
