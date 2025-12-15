# evaluate.py
import csv
import os
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from autoencoder import DAE
from dataset import load_and_resize, add_gaussian_noise, add_salt_and_pepper_noise, make_splits, IMG_SIZE
from filters import gaussian_filter, median_filter, to_uint8

os.makedirs("results/samples", exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)

# Experimental Parameters
GAUSSIAN_SIGMAS = [15, 25, 50]
SP_PROBS = [0.05, 0.1, 0.2]
METHODS = ["median", "gaussian", "dae_gaussian", "dae_snp"]


def load_model(weight_path: str, device: torch.device) -> DAE:
    model = DAE().to(device)
    if not os.path.exists(weight_path):
        raise FileNotFoundError(
            f"Weight file {weight_path} not found. Please run train_dae.py first."
        )
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def eval_single_image(
        clean_img: np.ndarray,
        noise_type: str,
        noise_level: float,
        dae_gau_model: DAE,
        dae_snp_model: DAE,
        device: torch.device,
        ksize: int = 5,
) -> Tuple[np.ndarray, dict]:
    """
    Evaluates all filters on a single image.
    """
    # 1. Add Noise
    if noise_type == "gaussian":
        noisy_img = add_gaussian_noise(clean_img, noise_level)
    elif noise_type == "saltpepper":
        noisy_img = add_salt_and_pepper_noise(clean_img, noise_level)
    else:
        raise ValueError("Invalid noise_type")

    res = {"time_ms": {}}
    out_images = {}

    # 2. Classical Filters
    t0 = time.time()
    med_out = median_filter(noisy_img, ksize=ksize)
    res["time_ms"]["median"] = (time.time() - t0) * 1000
    out_images["median"] = med_out

    t0 = time.time()
    gau_out = gaussian_filter(noisy_img, ksize=ksize, sigma=1.0)
    res["time_ms"]["gaussian"] = (time.time() - t0) * 1000
    out_images["gaussian"] = gau_out

    # 3. DAEs
    x = torch.from_numpy(noisy_img.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    # DAE (Gaussian Specialist)
    t0 = time.time()
    with torch.no_grad():
        out_gau = dae_gau_model(x).clamp(0, 1).cpu().squeeze(0).numpy().transpose(1, 2, 0)
    res["time_ms"]["dae_gaussian"] = (time.time() - t0) * 1000
    out_images["dae_gaussian"] = out_gau

    # DAE (S&P Specialist)
    t0 = time.time()
    with torch.no_grad():
        out_snp = dae_snp_model(x).clamp(0, 1).cpu().squeeze(0).numpy().transpose(1, 2, 0)
    res["time_ms"]["dae_snp"] = (time.time() - t0) * 1000
    out_images["dae_snp"] = out_snp

    # 4. Metrics
    for name, out_img in out_images.items():
        p = psnr(clean_img, out_img, data_range=1.0)
        s = ssim(clean_img, out_img, channel_axis=2, data_range=1.0)
        res[name] = (p, s)

    return noisy_img, out_images, res


def save_sample_strip_labeled(
        clean: np.ndarray,
        noisy: np.ndarray,
        med: np.ndarray,
        gau: np.ndarray,
        dae_gau: np.ndarray,
        dae_snp: np.ndarray,
        out_path: str,
):
    """
    Saves a labeled, professional-looking strip for the report.
    """
    # 1. Prepare Data
    images = [clean, noisy, med, gau, dae_gau, dae_snp]
    labels = ["Original", "Noisy Input", "Median", "Gaussian", "DAE (Gau)", "DAE (S&P)"]

    labeled_panels = []

    # 2. Settings for aesthetics
    header_height = 25  # Height of white bar for text
    separator_width = 5  # Width of whitespace between images
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    font_thickness = 1
    font_color = (0, 0, 0)  # Black text

    for img, label in zip(images, labels):
        # Convert to 0-255 uint8
        img_uint8 = to_uint8(img)
        h, w, c = img_uint8.shape

        # Create canvas (Image + Header)
        canvas = np.ones((h + header_height, w, c), dtype=np.uint8) * 255  # White background

        # Paste Image
        canvas[header_height:, :] = img_uint8

        # Calculate Text Position (Centered)
        text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (header_height + text_size[1]) // 2 - 2  # Slightly adjusted for vertical center

        # Draw Text
        cv2.putText(canvas, label, (text_x, text_y), font, font_scale, font_color, font_thickness, cv2.LINE_AA)

        labeled_panels.append(canvas)

    # 3. Add vertical whitespace separators
    final_strip = []
    separator = np.ones((labeled_panels[0].shape[0], separator_width, 3), dtype=np.uint8) * 255

    for i, panel in enumerate(labeled_panels):
        final_strip.append(panel)
        if i < len(labeled_panels) - 1:  # Don't add separator after last image
            final_strip.append(separator)

    # 4. Combine and Save
    full_strip = np.hstack(final_strip)
    full_strip_bgr = cv2.cvtColor(full_strip, cv2.COLOR_RGB2BGR)

    success = cv2.imwrite(out_path, full_strip_bgr)
    if success:
        print(f"Saved labeled sample: {out_path}")
    else:
        print(f"Error saving {out_path}")


def evaluate_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    _, _, test_paths = make_splits("data/clean", val_split=0.15, test_split=0.15)

    DAE_GAU_PATH = "models/dae_gaussian25.pth"
    DAE_SNP_PATH = "models/dae_saltpepper10prob.pth"

    dae_gau_model = load_model(DAE_GAU_PATH, device)
    dae_snp_model = load_model(DAE_SNP_PATH, device)

    csv_path = "results/metrics/metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "noise_type", "level", "method", "psnr", "ssim", "time_ms"])

        all_evals = []
        all_evals.extend([("gaussian", s) for s in GAUSSIAN_SIGMAS])
        all_evals.extend([("saltpepper", p) for p in SP_PROBS])

        for idx, path in enumerate(test_paths):
            clean = load_and_resize(path, IMG_SIZE)

            for noise_type, level in all_evals:
                # Only log for the first few to keep console clean
                if idx < 1:
                    print(f"Evaluating {os.path.basename(path)} on {noise_type}@{level}...")

                noisy, out_images, res = eval_single_image(
                    clean, noise_type, level, dae_gau_model, dae_snp_model, device, ksize=5
                )

                for m in METHODS:
                    p, s = res[m]
                    t = res["time_ms"][m]
                    writer.writerow([os.path.basename(path), noise_type, level, m, p, s, t])

                # Save sample strips (first 3 images only)
                if idx < 3:
                    base = os.path.splitext(os.path.basename(path))[0]
                    level_str = int(level) if noise_type == 'gaussian' else int(level * 100)
                    out_name = f"{base}_{noise_type}@{level_str}.png"
                    out_path = os.path.join("results/samples", out_name)

                    save_sample_strip_labeled(
                        clean,
                        noisy,
                        out_images["median"],
                        out_images["gaussian"],
                        out_images["dae_gaussian"],
                        out_images["dae_snp"],
                        out_path
                    )

    print("Saved metrics to", csv_path)


if __name__ == "__main__":
    evaluate_all()