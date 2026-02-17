import torch
import numpy as np
import matplotlib.pyplot as plt


def visualize_segmentation(
    image,
    gt_mask,
    pred_mask,
    threshold=0.5
):
    """
    image: [3, H, W] tensor
    gt_mask: [1, H, W] tensor
    pred_mask: [1, H, W] tensor (logits)
    """

    image = image.permute(1, 2, 0).cpu().numpy()
    gt_mask = gt_mask.squeeze().cpu().numpy()
    pred_mask = torch.sigmoid(pred_mask).squeeze().cpu().numpy()
    pred_mask = (pred_mask > threshold).astype(np.float32)

    # Overlay
    overlay = image.copy()
    overlay[:, :, 1] = np.maximum(
        overlay[:, :, 1],
        pred_mask * 255
    )

    fig, axs = plt.subplots(1, 4, figsize=(18, 5))

    axs[0].imshow(image)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(gt_mask, cmap="gray")
    axs[1].set_title("Ground Truth")
    axs[1].axis("off")

    axs[2].imshow(pred_mask, cmap="gray")
    axs[2].set_title("Prediction")
    axs[2].axis("off")

    axs[3].imshow(overlay.astype(np.uint8))
    axs[3].set_title("Overlay (Prediction)")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()
