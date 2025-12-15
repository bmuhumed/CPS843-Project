# dataset.py
import glob
import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# You can change this if you want larger images
IMG_SIZE = 128


def load_and_resize(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """
    Load an image from disk, convert to RGB, resize, and normalize to [0,1].
    Returns float32 HxWx3.
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    return img


def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Add Gaussian noise with std 'sigma' (0–255 scale) to an image in [0,1].
    """
    noise = np.random.normal(0.0, sigma / 255.0, img.shape).astype(np.float32)
    noisy = np.clip(img + noise, 0.0, 1.0)
    return noisy


def add_salt_and_pepper_noise(img: np.ndarray, prob: float) -> np.ndarray:
    """
    Add Salt & Pepper noise to an image in [0,1].
    'prob' is the density of the noise (0.0 to 1.0).
    """
    noisy = np.copy(img)
    total_pixels = img.size // img.shape[2]  # H * W

    # Calculate number of salt/pepper pixels
    num_salt = int(prob * total_pixels / 2)
    num_pepper = int(prob * total_pixels / 2)

    # Salt (white pixels, value=1.0)
    coords_salt = [np.random.randint(0, s - 1, num_salt) for s in img.shape[:2]]
    for i in range(img.shape[2]):  # Apply to all color channels
        noisy[coords_salt[0], coords_salt[1], i] = 1.0

    # Pepper (black pixels, value=0.0)
    coords_pepper = [np.random.randint(0, s - 1, num_pepper) for s in img.shape[:2]]
    for i in range(img.shape[2]):
        noisy[coords_pepper[0], coords_pepper[1], i] = 0.0

    return noisy


class NoisyCleanDatasetGaussian(Dataset):
    """Dataset for fixed Gaussian noise level sigma."""

    def __init__(self, img_paths: List[str], sigma: float, img_size: int = IMG_SIZE):
        self.img_paths = img_paths
        self.sigma = sigma
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        path = self.img_paths[idx]
        clean = load_and_resize(path, self.img_size)
        noisy = add_gaussian_noise(clean, self.sigma)

        # HWC -> CHW for PyTorch
        clean_t = torch.from_numpy(clean.transpose(2, 0, 1))
        noisy_t = torch.from_numpy(noisy.transpose(2, 0, 1))

        return noisy_t, clean_t


class NoisyCleanDatasetSNP(Dataset):
    """Dataset for fixed S&P noise level probability."""

    def __init__(self, img_paths: List[str], prob: float, img_size: int = IMG_SIZE):
        self.img_paths = img_paths
        self.prob = prob
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        path = self.img_paths[idx]
        clean = load_and_resize(path, self.img_size)
        noisy = add_salt_and_pepper_noise(clean, self.prob)  # Use S&P noise

        # HWC -> CHW for PyTorch
        clean_t = torch.from_numpy(clean.transpose(2, 0, 1))
        noisy_t = torch.from_numpy(noisy.transpose(2, 0, 1))

        return noisy_t, clean_t


def make_splits(
        root_dir: str = "data/clean",
        val_split: float = 0.15,
        test_split: float = 0.15,
) -> Tuple[list, list, list]:
    """Split the image paths into train / val / test lists."""
    paths = sorted(glob.glob(os.path.join(root_dir, "*.*")))
    if len(paths) < 10:
        raise ValueError(f"Not enough images in {root_dir}. Found {len(paths)}")

    n_total = len(paths)
    n_test = int(n_total * test_split)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val - n_test

    train_paths = paths[:n_train]
    val_paths = paths[n_train:n_train + n_val]
    test_paths = paths[n_train + n_val:]

    return train_paths, val_paths, test_paths


def make_dataloaders(
        root_dir: str = "data/clean",
        noise_param: float = 25,
        noise_type: str = "gaussian",
        batch_size: int = 4,
        img_size: int = IMG_SIZE,
        val_split: float = 0.15,
        test_split: float = 0.15,
) -> Tuple[DataLoader, DataLoader, list]:
    """Create train, val dataloaders and also return test_paths list."""
    train_paths, val_paths, test_paths = make_splits(root_dir, val_split, test_split)

    if noise_type == "gaussian":
        # noise_param is sigma
        train_ds = NoisyCleanDatasetGaussian(train_paths, noise_param, img_size)
        val_ds = NoisyCleanDatasetGaussian(val_paths, noise_param, img_size)
    elif noise_type == "saltpepper":
        # noise_param is probability
        train_ds = NoisyCleanDatasetSNP(train_paths, noise_param, img_size)
        val_ds = NoisyCleanDatasetSNP(val_paths, noise_param, img_size)
    else:
        raise ValueError("Invalid noise_type for DAE training.")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_paths