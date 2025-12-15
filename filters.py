# filters.py
import cv2
import numpy as np
import os


def to_uint8(img_f32: np.ndarray) -> np.ndarray:
    """float32 [0,1] -> uint8 [0,255]"""
    return (np.clip(img_f32, 0.0, 1.0) * 255).astype(np.uint8)


def to_float(img_u8: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> float32 [0,1]"""
    return img_u8.astype(np.float32) / 255.0


def gaussian_filter(img_f32: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Apply Gaussian blur to an RGB image in [0,1].
    ksize must be odd: 3,5,7,...
    """
    k = (ksize, ksize)
    img_u8 = to_uint8(img_f32)
    out_u8 = cv2.GaussianBlur(img_u8, k, sigmaX=sigma)
    return to_float(out_u8)


def median_filter(img_f32: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Apply median filter to an RGB image in [0,1].
    ksize must be odd: 3,5,7,...
    """
    img_u8 = to_uint8(img_f32)
    out_u8 = cv2.medianBlur(img_u8, ksize)
    return to_float(out_u8)


# Small demo if you run this file directly
if __name__ == "__main__":
    os.makedirs("results/samples", exist_ok=True)
    path = "data/clean"  # put any image name here to test if you want
    print("filters.py demo: adjust code to point to a specific file if needed.")
