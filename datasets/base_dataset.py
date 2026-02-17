import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        img_size=(512, 512),
        scale_factor=2
    ):
        """
        Base dataset for DS2F framework

        Args:
            image_dir (str): path to images
            mask_dir (str): path to masks
            img_size (tuple): HR image size (H, W)
            scale_factor (int): downsampling factor
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.scale_factor = scale_factor

        self.image_names = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.image_names)

    def read_image(self, path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        return img

    def read_mask(self, path, lr_size=False):
      mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
      if lr_size:
        h, w = self.img_size
        mask = cv2.resize(
            mask,
            (w // self.scale_factor, h // self.scale_factor)
        )
      else:
        mask = cv2.resize(mask, self.img_size)
      mask = (mask > 0).astype(np.float32)
      return mask


    def downsample(self, img):
        h, w, _ = img.shape
        lr = cv2.resize(
            img,
            (w // self.scale_factor, h // self.scale_factor),
            interpolation=cv2.INTER_CUBIC
        )
        return lr

    def to_tensor(self, img):
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).float()
