import torch
from losses.seg_loss import DiceLoss
from losses.sr_loss import SRLoss
from losses.task_interaction_loss import TaskInteractionLoss


@torch.no_grad()
def validate_one_epoch(
    model,
    dataloader,
    device,
    lambda_ti=1.0
):
    model.eval()

    seg_loss_fn = DiceLoss()
    sr_loss_fn = SRLoss()
    ti_loss_fn = TaskInteractionLoss(seg_loss_fn, sr_loss_fn)

    total_loss = 0.0
    total_dice = 0.0
    num_batches = 0

    for batch in dataloader:
        lr = batch["lr"].to(device)
        hr = batch["hr"].to(device)
        mask = batch["mask"].to(device)

        outputs = model(lr)

        # ---- Losses ----
        loss_seg = seg_loss_fn(outputs["seg"], mask)
        loss_sr = sr_loss_fn(outputs["sr"], hr)
        loss_ti = ti_loss_fn(
            outputs["fuse_seg"],
            outputs["fuse_sr"],
            mask,
            hr
        )

        loss = loss_seg + loss_sr + lambda_ti * loss_ti
        total_loss += loss.item()

        # ---- Dice score (for validation reporting) ----
        probs = torch.sigmoid(outputs["seg"])
        preds = (probs > 0.5).float()

        intersection = (preds * mask).sum()
        union = preds.sum() + mask.sum()

        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        total_dice += dice.item()

        num_batches += 1

    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches

    return avg_loss, avg_dice
