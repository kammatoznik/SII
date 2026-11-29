"""Dataset and metric helpers for the prepared Oxford Pets PNG files."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PetSegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int = 128, augment: bool = False):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.images_dir = self.root / split / "images"
        self.masks_dir = self.root / split / "masks"
        self.image_paths = sorted(self.images_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(
                f"Нет изображений в {self.images_dir}. Сначала запустите prepare_data.py."
            )
        missing_masks = [p.stem for p in self.image_paths if not (self.masks_dir / p.name).is_file()]
        if missing_masks:
            raise FileNotFoundError(f"Не найдена маска для {len(missing_masks)} изображения(й), например {missing_masks[0]}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        mask_path = self.masks_dir / image_path.name
        resampling = getattr(Image, "Resampling", Image)
        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), resampling.BILINEAR
        )
        mask = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), resampling.NEAREST
        )

        image_array = np.asarray(image, dtype=np.float32).copy() / 127.5 - 1.0
        mask_array = np.asarray(mask, dtype=np.uint8).copy()
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array.astype(np.int64))

        if self.augment and torch.rand(()) < 0.5:
            image_tensor = torch.flip(image_tensor, dims=(2,))
            mask_tensor = torch.flip(mask_tensor, dims=(1,))
        return image_tensor, mask_tensor


def segmentation_metrics(logits, targets, ignore_index=255):
    predictions = logits.argmax(dim=1)
    valid = targets != ignore_index
    foreground_true = (targets == 1) & valid
    foreground_pred = (predictions == 1) & valid
    intersection = (foreground_true & foreground_pred).sum().item()
    union = (foreground_true | foreground_pred).sum().item()
    true_count = foreground_true.sum().item()
    pred_count = foreground_pred.sum().item()
    valid_count = valid.sum().item()
    correct = ((predictions == targets) & valid).sum().item()
    dice = (2 * intersection / (true_count + pred_count)) if true_count + pred_count else 1.0
    iou = (intersection / union) if union else 1.0
    pixel_accuracy = correct / valid_count if valid_count else 0.0
    return intersection, union, true_count, pred_count, correct, valid_count, dice, iou, pixel_accuracy
