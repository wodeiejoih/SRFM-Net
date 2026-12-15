"""Model initialization and optimization for the baseline."""

from torch import nn, optim

from .baseline import AbsoluteDifferenceNet


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def _initialize(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def define_G(args, device, *, from_checkpoint=False):
    model = AbsoluteDifferenceNet(pretrained=args.pretrained and not from_checkpoint).to(device)
    if not from_checkpoint:
        model.decoder.apply(_initialize)
    if len(args.gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=args.gpu_ids)
    return model


def build_optimizer(model, args):
    decay = {"sgd": 0.0005, "adam": 0.0, "adamw": 0.05}[args.optimizer]
    params = model.parameters()
    if args.optimizer == "sgd":
        optimizer = optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=decay)
    elif args.optimizer == "adam":
        optimizer = optim.Adam(params, lr=args.lr, weight_decay=decay)
    else:
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=decay, betas=(0.9, 0.999))

    if args.lr_policy == "linear":
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda epoch: 1 - epoch / (args.max_epochs + 1)
        )
    else:
        interval = args.lr_decay_iters or max(1, args.max_epochs // 3)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=interval, gamma=0.1)
    return optimizer, scheduler
