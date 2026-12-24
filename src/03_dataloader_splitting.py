"""
Member 3 — DataLoader & Splitting
Loads the prepared football image dataset, splits it into Train (70%),
Validation (15%), and Test (15%), and returns PyTorch DataLoaders.
"""

from pathlib import Path
import importlib
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

# Import Member 2's preprocessing pipeline
preprocessing = importlib.import_module("02_image_preprocessing")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "processed_data" / "images_dataset"


def get_dataloaders(data_dir: Path = DEFAULT_DATA_DIR, batch_size: int = 32, seed: int = 42):
    transform = preprocessing.get_transforms()
    full_dataset = datasets.ImageFolder(root=str(data_dir), transform=transform)
    class_names = full_dataset.classes

    total = len(full_dataset)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size

    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    split_info = {
        "classes": class_names,
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
    }
    return train_loader, val_loader, test_loader, split_info


if __name__ == "__main__":
    tr, va, te, info = get_dataloaders()
    images, labels = next(iter(tr))
    print("Split Info:", info)
    print("Sample Batch -> images:", tuple(images.shape), "| labels:", tuple(labels.shape))
