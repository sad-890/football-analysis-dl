"""
Member 2 — Image Preprocessing
Defines the PyTorch torchvision.transforms.v2 preprocessing pipeline
for football match images (Resize, ToImage, ToDtype, Normalize).
"""

import torch
from torchvision.transforms import v2


def get_transforms(image_size: tuple[int, int] = (128, 128)):
    """Return the standard preprocessing transform for train/val/test images."""
    return v2.Compose([
        v2.ToImage(),
        v2.Resize(image_size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


if __name__ == "__main__":
    tf = get_transforms()
    print("Image Preprocessing Transform Pipeline:\n", tf)
