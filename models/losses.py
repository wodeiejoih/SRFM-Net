import torch
from torch.nn import functional as F


def cross_entropy(input, target, weight=None, reduction="mean", ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-2:] != target.shape[-2:]:
        input = F.interpolate(input, size=target.shape[1:], mode="bilinear", align_corners=True)

    return F.cross_entropy(
        input=input, target=target, weight=weight, ignore_index=ignore_index, reduction=reduction
    )


def build_loss(name, loader, device):
    if name == "ce":
        return cross_entropy

    if name in {"miou", "fl"}:
        counts = torch.zeros(2, dtype=torch.float64)
        for batch in loader:
            counts += torch.bincount(batch["L"].flatten().long(), minlength=2)
        if not counts.all():
            raise ValueError(f"{name} needs examples of both classes")
        frequency = (counts / counts.sum()).float().to(device)

    def criterion(logits, target):
        labels = target.squeeze(1).long()
        delta = logits[:, 1] - logits[:, 0]
        if name == "bce":
            return F.binary_cross_entropy_with_logits(delta, labels.float())
        if name == "dice":
            pred = delta.sigmoid()
            return 1 - (2 * (pred * labels).sum() + 1) / (pred.sum() + labels.sum() + 1)
        probabilities = logits.softmax(dim=1)
        truth = F.one_hot(labels, 2).permute(0, 3, 1, 2).float()
        if name == "fl":
            smooth = 1e-5
            pt = (truth.clamp(smooth, 1 - smooth) * probabilities).sum(1) + smooth
            return (-(1 - pt).square() * pt.log() / frequency[labels]).mean()
        intersection = (probabilities * truth).sum((2, 3))
        union = (probabilities + truth - probabilities * truth).sum((2, 3))
        iou = intersection / (union + 1e-8)
        if name == "miou":
            return -((1 - frequency) * iou).mean()
        if name == "mmiou":
            return -iou.min() - iou.mean()
        raise ValueError(f"Unsupported loss: {name}")

    return criterion
