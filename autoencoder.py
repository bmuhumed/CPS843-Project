# autoencoder.py
import torch.nn as nn


class DAE(nn.Module):
    """
    Simple convolutional denoising autoencoder.
    Input / output: (N,3,128,128) in [0,1].
    """
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),  # ensure output in [0,1]
        )

    def forward(self, x):
        z = self.enc(x)
        out = self.dec(z)
        return out
