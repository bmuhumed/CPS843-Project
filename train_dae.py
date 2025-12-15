# train_dae.py
import os
import torch
import torch.nn as nn
import torch.optim as optim

from autoencoder import DAE
from dataset import make_dataloaders

os.makedirs("models", exist_ok=True)


def train_dae(
    noise_param: float, # sigma for Gaussian, prob for S&P
    noise_type: str,
    epochs: int = 15,
    batch_size: int = 4,
    lr: float = 1e-3,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training DAE for {noise_type}@{noise_param} ---")
    print("Using device:", device)

    # Use the flexible make_dataloaders
    train_loader, val_loader, _ = make_dataloaders(
        root_dir="data/clean", noise_param=noise_param, noise_type=noise_type, batch_size=batch_size
    )

    model = DAE().to(device)
    # L1 Loss is standard for denoising
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Create unique path name for each model based on its training noise
    # e.g., "dae_gaussian25.pth" or "dae_saltpepper10prob.pth"
    param_str = f"{int(noise_param)}" if noise_type == "gaussian" else f"{int(noise_param*100)}prob"
    best_path = f"models/dae_{noise_type}{param_str}.pth"

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        running = 0.0
        for noisy, clean in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            out = model(noisy)
            loss = criterion(out, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += loss.item() * noisy.size(0)

        train_loss = running / len(train_loader.dataset)

        # ---- validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)
                out = model(noisy)
                loss = criterion(out, clean)
                val_loss += loss.item() * noisy.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch}/{epochs} | train L1={train_loss:.4f} | val L1={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)
            print(f"  → Saved best model to {best_path}")

    print(f"Training for {noise_type} complete. Best val L1: {best_val}")
    return best_path


if __name__ == "__main__":
    # Example usage: Train two different models
    train_dae(noise_param=25, noise_type="gaussian", epochs=15, batch_size=4, lr=1e-3)
    train_dae(noise_param=0.1, noise_type="saltpepper", epochs=15, batch_size=4, lr=1e-3)