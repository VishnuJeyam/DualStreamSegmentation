import torch
from utils.metrics import (
    dice_score,
    iou_score,
    sensitivity,
    specificity,
    accuracy,
    mcc
)


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()

    metrics_sum = {
        "dice": 0.0,
        "iou": 0.0,
        "sensitivity": 0.0,
        "specificity": 0.0,
        "accuracy": 0.0,
        "mcc": 0.0
    }

    num_batches = 0

    for batch in dataloader:
        lr = batch["lr"].to(device)
        mask = batch["mask"].to(device)

        outputs = model(lr)
        probs = torch.sigmoid(outputs["seg"])
        preds = (probs > 0.5).float()

        metrics_sum["dice"] += dice_score(preds, mask).item()
        metrics_sum["iou"] += iou_score(preds, mask).item()
        metrics_sum["sensitivity"] += sensitivity(preds, mask).item()
        metrics_sum["specificity"] += specificity(preds, mask).item()
        metrics_sum["accuracy"] += accuracy(preds, mask).item()
        metrics_sum["mcc"] += mcc(preds, mask).item()

        num_batches += 1

    for k in metrics_sum:
        metrics_sum[k] /= num_batches

    return metrics_sum
