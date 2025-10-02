import sys
import os
import math
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from snn_decomp import SNNContainer  # noqa: E402

# Reuse helpers from other example scripts (available when run from repo root or examples/)
try:
    import SNNDecomp as SNNDecompHelpers  # noqa: E402
except Exception:
    SNNDecompHelpers = None

try:
    # We only reuse the range_loss utility from generate_simple_mlp
    from generate_simple_mlp import range_loss as range_loss_penalty  # noqa: E402
except Exception:
    range_loss_penalty = None


class LatencyMLP(nn.Module):
    """
    Simple 1D -> 30 LIF -> 1 SNN MLP with latency input coding.

    - Input x in [0, 1] is encoded as a single spike at time t_fire = round((1 - x) * (T-1))
      so larger x spikes earlier.
    - Hidden layer uses first-to-fire behavior to prevent multiple spikes per neuron.
    - Output at each step is linear(fc2(spk_hidden)); final prediction is the time-average.
    """

    def __init__(self, n_hidden: int = 30, beta: float = 0.9, threshold: float = 1.0):
        super().__init__()
        self.fc1 = nn.Linear(1, n_hidden)
        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.fc2 = nn.Linear(n_hidden, 1)

    def forward(self, x: torch.Tensor, time_steps: int = 50) -> torch.Tensor:
        # Accept scalar, (B,), or (B,1)
        if x.dim() == 0:
            x = x.view(1, 1)
        elif x.dim() == 1:
            x = x.unsqueeze(1)
        elif x.dim() == 2 and x.size(1) == 1:
            pass
        else:
            raise ValueError("Input must be scalar, (B,), or (B,1)")

        B = x.size(0)
        device = x.device

        # Latency coding: earlier spike for larger value in [0,1]
        x_clamped = torch.clamp(x, 0.0, 1.0)
        t_fire = torch.round((1.0 - x_clamped) * (time_steps - 1)).long().squeeze(1)

        # First layer LIF state
        spk_rec = []
        mem1 = self.lif1.init_leaky()
        if mem1.numel() == 0:
            mem1 = torch.zeros(self.fc1.out_features, device=device)
        # Expand to batch
        if mem1.dim() == 1:
            mem1 = mem1.unsqueeze(0).expand(B, -1).contiguous()

        has_fired = torch.zeros(B, self.fc1.out_features, dtype=torch.bool, device=device)

        for t in range(time_steps):
            # One-hot spike for input at its latency time
            spk_in = (t_fire == t).float().view(B, 1)

            # Current into hidden layer from spike input
            cur1 = self.fc1(spk_in)

            # First-to-fire membrane update: freeze fired neurons
            mem1 = torch.where(has_fired, mem1, 0.9 * mem1 + cur1)
            spk1 = (mem1 >= 1.0).float()

            # Prevent further spikes once fired
            spk1 = torch.where(has_fired, torch.zeros_like(spk1), spk1)
            has_fired = has_fired | (spk1 > 0)

            # Soft reset
            mem1 = mem1 - spk1 * 1.0

            out = self.fc2(spk1)
            spk_rec.append(out)

        avg_output = torch.stack(spk_rec, dim=0).mean(dim=0)  # (B,1)
        return avg_output.squeeze(1)  # (B,)


def train(model: nn.Module, epochs: int, batch_size: int, time_steps: int, lr: float, device: torch.device):
    model.to(device)
    optimzier = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    print("=" * 60)
    print("Training 1D SNN Function Approximator (latency coding)")
    print("=" * 60)
    print(f"Hidden neurons: {model.fc1.out_features}")
    print(f"Time steps: {time_steps}")
    print(f"Learning rate: {lr}")

    for epoch in range(1, epochs + 1):
        # Sample x in [0,1]
        x = torch.rand(batch_size, device=device)
        y = torch.sin(2 * math.pi * x)

        optimzier.zero_grad()
        y_hat = model(x, time_steps=time_steps)
        loss = mse(y_hat, y)

        # Optional small range penalty to reuse helper from generate_simple_mlp
        if range_loss_penalty is not None:
            loss = loss + 0.01 * range_loss_penalty(y_hat, -1.2, 1.2)

        loss.backward()
        optimzier.step()

        if epoch % max(1, epochs // 20) == 0:
            with torch.no_grad():
                x_val = torch.linspace(0, 1, 256, device=device)
                y_val = torch.sin(2 * math.pi * x_val)
                y_pred = model(x_val, time_steps=time_steps)
                val_mse = mse(y_pred, y_val).item()
                print(f"Epoch {epoch:4d}/{epochs} | TrainLoss: {loss.item():.6f} | ValMSE: {val_mse:.6f}")

    return model


def evaluate(model: nn.Module, time_steps: int, device: torch.device):
    model.eval()
    with torch.no_grad():
        x_grid = torch.linspace(0, 1, 1000, device=device)
        y_true = torch.sin(2 * math.pi * x_grid)
        y_pred = model(x_grid, time_steps=time_steps)
        mse = nn.functional.mse_loss(y_pred, y_true).item()

    print("\n" + "=" * 60)
    print("Final evaluation on 1000 samples:")
    print(f"MSE: {mse:.6f}")

    return x_grid.cpu(), y_true.cpu(), y_pred.cpu()


def analyze_with_container(model: nn.Module, time_steps: int):
    # Use SNNContainer directly on the model instance
    container = SNNContainer(model=model, encoding_scheme="first-to-fire", time_steps=time_steps)

    print("\n" + "=" * 60)
    print("Container Architecture Summary:")
    if SNNDecompHelpers is not None:
        try:
            SNNDecompHelpers.display_architecture(container)
            SNNDecompHelpers.display_lif_layers(container, show_params=False)
        except Exception:
            print(container)
            lif_layers = container.get_lif_layers()
            print(f"Found {len(lif_layers)} LIF layers")
    else:
        print(container)
        lif_layers = container.get_lif_layers()
        print(f"Found {len(lif_layers)} LIF layers")


def save_model(model: nn.Module, save_name: str = "latency_mlp_snn.pth") -> Path:
    output_dir = Path(__file__).parent.parent / "checkpoints"
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / save_name
    torch.save(model.state_dict(), save_path)
    print(f"\nModel state_dict saved to: {save_path}")
    print("=" * 60)
    return save_path


def main():
    parser = argparse.ArgumentParser(description="1D Function Approximation with SNN (latency coding)")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--time-steps", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("1D Function Approximation: y = sin(2πx), x in [0,1]")
    print("Input encoding: latency (earlier spike = larger value)")
    print("Target neurons: ~30 spiking neurons in hidden layer")

    model = LatencyMLP(n_hidden=args.hidden)
    model = train(model, epochs=args.epochs, batch_size=args.batch_size, time_steps=args.time_steps, lr=args.lr, device=device)
    evaluate(model, time_steps=args.time_steps, device=device)
    analyze_with_container(model, time_steps=args.time_steps)
    save_model(model)


if __name__ == "__main__":
    main()
