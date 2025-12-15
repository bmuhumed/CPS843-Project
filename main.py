# main.py
"""
Simple driver script:
1) Train the denoising autoencoder on Gaussian noise (sigma=25)
2) Train a second denoising autoencoder on Salt & Pepper noise (prob=0.1)
3) Evaluate classical filters + DAEs across both noise types and levels
"""

from train_dae import train_dae
from evaluate import evaluate_all


if __name__ == "__main__":
    # --- TRAINING PHASE ---
    # 1. Train Gaussian DAE (Ideal for comparison against Gaussian Filter)
    # The saved model will be: models/dae_gaussian25.pth
    train_dae(noise_param=25, noise_type="gaussian", epochs=15, batch_size=4, lr=1e-3)

    # 2. Train Salt & Pepper DAE (Ideal for comparison against Median Filter)
    # Using 10% probability. The saved model will be: models/dae_saltpepper10prob.pth
    train_dae(noise_param=0.1, noise_type="saltpepper", epochs=15, batch_size=4, lr=1e-3)

    # --- EVALUATION PHASE ---
    # Runs evaluation, loading both models and testing against all noise types
    evaluate_all()