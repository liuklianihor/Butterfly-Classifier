"""Data loading: ImageFolder + augmentations."""
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_datasets(data_dir):
    data_dir = Path(data_dir)
    val_dir = data_dir / "valid" if (data_dir / "valid").exists() else data_dir / "val"
    train = datasets.ImageFolder(data_dir / "train", get_transforms(True))
    val = datasets.ImageFolder(val_dir, get_transforms(False))
    test = datasets.ImageFolder(data_dir / "test", get_transforms(False))
    return train, val, test


def get_loaders(data_dir, batch_size=32, num_workers=2):
    train, val, test = get_datasets(data_dir)
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=num_workers)
    return mk(train, True), mk(val, False), mk(test, False), train.classes
