from typing import Tuple
import torch
import torchvision.transforms as T
from train_clasificator.config import DINO_IMAGE_SIZE


def get_train_test_transforms(base_model: str, img_size: Tuple[int, int]):
    """Return (train_transforms, test_transforms) depending on backbone.

    Keeps the same augmentations previously embedded in data_utils.
    """
    name = str(base_model).lower()
    if name == "dinov2":
        H = W = int(DINO_IMAGE_SIZE)
        normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        train_tfms = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(degrees=90)], p=0.75),
            T.RandomResizedCrop(size=(H, W), scale=(0.9, 1.1), ratio=(0.9, 1.1)),
            T.ColorJitter(brightness=0.18, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
            T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05), shear=5),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            T.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0)),
            T.Lambda(lambda t: (t + 0.03 * torch.randn_like(t)).clamp(0.0, 1.0)),
            normalize,
            T.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ])
        test_tfms = T.Compose([
            T.Resize((H, W)),
            T.ToTensor(),
            normalize,
        ])
        return train_tfms, test_tfms
    else:
        H, W = img_size
        train_tfms = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(degrees=90)], p=0.75),
            T.RandomResizedCrop(size=(H, W), scale=(0.9, 1.1), ratio=(0.9, 1.1)),
            T.ColorJitter(brightness=0.18, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
            T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05), shear=5),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            T.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0)),
            T.Lambda(lambda t: t + 0.03 * torch.randn_like(t)),
            T.Lambda(lambda t: t.clamp(0.0, 1.0)),
            T.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ])
        test_tfms = T.Compose([
            T.Resize((H, W)),
            T.ToTensor(),
        ])
        return train_tfms, test_tfms
