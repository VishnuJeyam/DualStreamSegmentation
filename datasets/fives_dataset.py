import os
import torch
from datasets.base_dataset import BaseDataset


class FIVESDataset(BaseDataset):
    def __init__(
        self,
        root_dir,
        split="train",
        img_size=(512, 512),
        scale_factor=2
    ):
        image_dir = os.path.join(
            root_dir, "FIVES", split, "images"
        )
        mask_dir = os.path.join(
            root_dir, "FIVES", split, "masks"
        )

        super().__init__(
            image_dir=image_dir,
            mask_dir=mask_dir,
            img_size=img_size,
            scale_factor=scale_factor
        )

    def __getitem__(self, idx):
      img_name = self.image_names[idx]
      img_path = os.path.join(self.image_dir, img_name)
      mask_path = os.path.join(self.mask_dir, img_name)
      # HR image
      hr_img = self.read_image(img_path)
      # LR image (encoder input)
      lr_img = self.downsample(hr_img)
      
      # 🔥 LR mask ONLY (for segmentation)
      mask_lr = self.read_mask(mask_path, lr_size=True)
      hr_img = self.to_tensor(hr_img)
      lr_img = self.to_tensor(lr_img)
      mask_lr = torch.from_numpy(mask_lr).unsqueeze(0)
      return {
        "lr": lr_img,
        "hr": hr_img,
        "mask": mask_lr   # ONLY LR mask is returned
        }

