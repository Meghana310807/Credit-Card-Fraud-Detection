"""
Step 2 - The autoencoder.

Architecture (matches the reference repo exactly):

    input_dim -> 64 -> 32 -> 16   (encoder)   16 = bottleneck (latent code)
    16 -> 32 -> 64 -> input_dim   (decoder)

  - ReLU between hidden layers.
  - NO activation on the bottleneck -> latent code can be any real value.
  - NO activation on the output    -> inputs are StandardScaler'd (can be
    negative), so reconstruction must be unbounded regression. Loss = MSE.

Why this detects fraud:
  The 16-unit bottleneck is narrower than the 29-dim input, so the net can't
  just copy input -> output. Trained on NORMAL rows only, it learns the cheapest
  encoding of "what normal looks like". A fraud sits off that manifold, so it
  reconstructs poorly -> high MSE -> flagged as anomalous.
"""
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )

        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def encode(self, x):
        """Return the 16-dim latent code (handy for inspection / plots)."""
        return self.encoder(x)


if __name__ == "__main__":
    input_dim = 29  # V1..V28 + Amount
    model = Autoencoder(input_dim)

    x = torch.randn(8, input_dim)   # fake batch of 8 transactions
    z = model.encode(x)
    out = model(x)

    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print()
    print(f"input  : {tuple(x.shape)}")
    print(f"latent : {tuple(z.shape)}   <- 16-unit bottleneck")
    print(f"output : {tuple(out.shape)}  <- must match input")
    assert out.shape == x.shape, "reconstruction shape must match input"
    print(f"\ntrainable parameters: {n_params:,}")