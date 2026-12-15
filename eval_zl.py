"""Evaluate a trained SRFM-Net checkpoint without starting training."""

import utils
from main_zl import parse_args
from models.evaluator import test


def main(argv=None):
    args = parse_args(argv, evaluation=True)
    device = utils.get_device(args)
    utils.seed_everything(args.seed)
    return test(args, device, args.split, args.checkpoint_name)


if __name__ == "__main__":
    main()
