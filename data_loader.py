"""
data_loader.py
==============
CIFAR-10 DataLoader setup.

Downloads the dataset automatically on first run into ./data/
Applies standard augmentations for training and normalization for both splits.
"""

from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# CIFAR-10 channel mean and std (pre-computed on the training set)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Return (train_loader, test_loader) for CIFAR-10.

    Args:
        batch_size:  Samples per batch.
        num_workers: Parallel data-loading workers.
    """

    # Training: random augmentations to improve generalisation
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # Test: only normalise (no augmentation)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train)

    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True)

    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    print(f"CIFAR-10 loaded — "
          f"Train: {len(train_set)} samples | Test: {len(test_set)} samples")

    return train_loader, test_loader
