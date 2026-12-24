import torch
import torch.nn.functional as F


def soft_tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1.0,
) -> torch.Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    tp = (probs * targets).sum(dim=1)
    fp = (probs * (1.0 - targets)).sum(dim=1)
    fn = ((1.0 - probs) * targets).sum(dim=1)
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return (1.0 - tversky).mean()


def compute_loss(mask_logits, det_logit, targets, labels, loss_type: str = "bce_dice"):
    bce = F.binary_cross_entropy_with_logits(mask_logits, targets)
    det_loss = F.binary_cross_entropy_with_logits(det_logit.squeeze(-1), labels)
    if loss_type == "tversky_focal":
        tversky = soft_tversky_loss(mask_logits, targets, alpha=0.3, beta=0.7)
        focal = F.binary_cross_entropy_with_logits(mask_logits, targets, reduction="none")
        pt = torch.exp(-focal)
        focal_loss = ((1.0 - pt) ** 2 * focal).mean()
        return 0.5 * tversky + 0.3 * focal_loss + 0.2 * det_loss
    probs = torch.sigmoid(mask_logits).flatten(1)
    t = targets.flatten(1)
    dice = 1.0 - (2.0 * (probs * t).sum(dim=1) + 1.0) / (probs.sum(dim=1) + t.sum(dim=1) + 1.0)
    return 0.4 * bce + 0.4 * dice.mean() + 0.2 * det_loss
