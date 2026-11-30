"""Binary segmentation metrics used by the training and validation loops.

Metrics are calculated per image and then averaged across the batch. Keeping
the implementation in PyTorch avoids the optional ``medpy`` dependency and
prevents batch size from silently changing the definition of a score.
"""

import torch


def _binary_counts(output, target, threshold=0.5):
    """Return per-image TP/FP/FN/TN counts for logit predictions."""
    if not torch.is_tensor(output):
        output = torch.as_tensor(output)
    if not torch.is_tensor(target):
        target = torch.as_tensor(target, device=output.device)

    prediction = torch.sigmoid(output.detach()) > threshold
    reference = target.detach() > 0.5

    if prediction.ndim == 2:
        prediction = prediction.unsqueeze(0)
        reference = reference.unsqueeze(0)

    prediction = prediction.reshape(prediction.shape[0], -1)
    reference = reference.reshape(reference.shape[0], -1)

    tp = (prediction & reference).sum(dim=1, dtype=torch.float64)
    fp = (prediction & ~reference).sum(dim=1, dtype=torch.float64)
    fn = (~prediction & reference).sum(dim=1, dtype=torch.float64)
    tn = (~prediction & ~reference).sum(dim=1, dtype=torch.float64)
    return tp, fp, fn, tn


def segmentation_metrics(output, target, threshold=0.5, eps=1e-7):
    """Return mean per-image IoU, Dice/F1, recall, precision and specificity."""
    tp, fp, fn, tn = _binary_counts(output, target, threshold)

    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    recall = (tp + eps) / (tp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    specificity = (tn + eps) / (tn + fp + eps)

    return {
        'iou': iou.mean().item(),
        'dice': dice.mean().item(),
        'recall': recall.mean().item(),
        'precision': precision.mean().item(),
        'specificity': specificity.mean().item(),
        'f1': dice.mean().item(),
    }


def iou_score(output, target):
    """Compatibility wrapper expected by the original training code."""
    metrics = segmentation_metrics(output, target)
    # HD95 is intentionally not reported by this project; callers ignore it.
    return metrics['iou'], metrics['dice'], 0.0


def dice_coef(output, target):
    """Soft Dice coefficient, averaged per image."""
    probabilities = torch.sigmoid(output)
    batch_size = target.shape[0]
    probabilities = probabilities.reshape(batch_size, -1)
    target = target.reshape(batch_size, -1)
    intersection = (probabilities * target).sum(dim=1)
    dice = (2.0 * intersection + 1e-5) / (
        probabilities.sum(dim=1) + target.sum(dim=1) + 1e-5
    )
    return dice.mean()


def indicators(output, target):
    """Legacy seven-value metric API with real classification statistics."""
    metrics = segmentation_metrics(output, target)
    return (
        metrics['iou'], metrics['dice'], 0.0, 0.0,
        metrics['recall'], metrics['specificity'], metrics['precision']
    )
