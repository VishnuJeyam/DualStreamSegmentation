import torch
from losses.seg_loss import DiceLoss
from losses.sr_loss import SRLoss
from losses.task_interaction_loss import TaskInteractionLoss


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    lambda_ti=1.0
):
    model.train()

    seg_loss_fn = DiceLoss()
    sr_loss_fn = SRLoss()
    ti_loss_fn = TaskInteractionLoss(seg_loss_fn, sr_loss_fn)

    total_loss = 0.0

    for batch in dataloader:
        lr = batch["lr"].to(device)
        hr = batch["hr"].to(device)
        mask = batch["mask"].to(device)

        outputs = model(lr)

        loss_seg = seg_loss_fn(outputs["seg"], mask)
        loss_sr = sr_loss_fn(outputs["sr"], hr)
        loss_ti = ti_loss_fn(
            outputs["fuse_seg"],
            outputs["fuse_sr"],
            mask,
            hr
        )

        loss = loss_seg + loss_sr + lambda_ti * loss_ti

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)
