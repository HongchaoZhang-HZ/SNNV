import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn
import numpy as np
from pathlib import Path

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x, time_steps=25):
        batch_mode = x.dim() > 1
        if not batch_mode:
            x = x.unsqueeze(0)

        spk_rec = []
        mem1 = self.lif1.init_leaky()
        if mem1.numel() == 0:
            mem1 = torch.zeros(8)

        has_fired = torch.zeros(8, dtype=torch.bool)

        for t in range(time_steps):
            cur1 = self.fc1(x)

            # First-to-fire: only update membrane for neurons that haven't fired
            mem1 = torch.where(has_fired, mem1, 0.9 * mem1 + cur1)
            spk1 = (mem1 >= 1.0).float()

            # First-to-fire: prevent neurons from firing again
            spk1 = torch.where(has_fired, torch.zeros_like(spk1), spk1)
            has_fired = has_fired | (spk1 > 0)

            # Soft reset
            mem1 = mem1 - spk1 * 1.0

            out = self.fc2(spk1)
            spk_rec.append(out)

        avg_output = torch.stack(spk_rec).mean(dim=0)

        if not batch_mode:
            avg_output = avg_output.squeeze(0)

        return avg_output

def range_loss(output, target_min, target_max):
    below_min = torch.relu(target_min - output)
    above_max = torch.relu(output - target_max)
    loss = (below_min.pow(2) + above_max.pow(2)).mean()
    return loss

print("="*60)
print("Generating and Training Simple MLP SNN")
print("="*60)

model = SimpleMLP()

print("\nModel Architecture:")
print(model)
print("\nInput space: [-2, 2]^2")
print("Target output range: [-0.5, 0.01] x [0, 0.3]")
print(f"\nfc1 weight shape: {model.fc1.weight.shape}")
print(f"fc1 bias shape: {model.fc1.bias.shape}")
print(f"fc2 weight shape: {model.fc2.weight.shape}")
print(f"fc2 bias shape: {model.fc2.bias.shape}")

print("\n" + "="*60)
print("Training Model")
print("="*60)

optimizer = optim.Adam(model.parameters(), lr=0.001)

target_range = torch.tensor([[-0.5, 0.01], [0, 0.3]])
target_min = target_range[:, 0]
target_max = target_range[:, 1]

n_epochs = 200
batch_size = 100

print(f"\nTarget range: [{target_min[0]:.2f}, {target_max[0]:.2f}] x [{target_min[1]:.2f}, {target_max[1]:.2f}]")
print(f"Training for {n_epochs} epochs with batch size {batch_size}\n")

for epoch in range(n_epochs):
    x1 = np.random.uniform(-2, 2, batch_size)
    x2 = np.random.uniform(-2, 2, batch_size)
    inputs = torch.tensor(np.column_stack([x1, x2]), dtype=torch.float32)

    optimizer.zero_grad()
    outputs = model(inputs)
    loss = range_loss(outputs, target_min, target_max)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        model.eval()
        with torch.no_grad():
            test_inputs = torch.tensor(np.column_stack([
                np.random.uniform(-2, 2, 100),
                np.random.uniform(-2, 2, 100)
            ]), dtype=torch.float32)

            test_outputs = model(test_inputs)

            in_range_0 = ((test_outputs[:, 0] >= target_min[0]) &
                         (test_outputs[:, 0] <= target_max[0])).float().mean()
            in_range_1 = ((test_outputs[:, 1] >= target_min[1]) &
                         (test_outputs[:, 1] <= target_max[1])).float().mean()
            in_range_both = (in_range_0 + in_range_1) / 2

            print(f"Epoch {epoch+1:3d}/{n_epochs} | Loss: {loss.item():.6f} | "
                  f"In-range: {100*in_range_both:.1f}% | "
                  f"Output range: [{test_outputs[:, 0].min():.3f}, {test_outputs[:, 0].max():.3f}] x "
                  f"[{test_outputs[:, 1].min():.3f}, {test_outputs[:, 1].max():.3f}]")

        model.train()

model.eval()
print("\n" + "="*60)
print("Final Evaluation on 1000 samples:")

with torch.no_grad():
    final_test_inputs = torch.tensor(np.column_stack([
        np.random.uniform(-2, 2, 1000),
        np.random.uniform(-2, 2, 1000)
    ]), dtype=torch.float32)

    final_outputs = model(final_test_inputs)

    in_range_dim0 = ((final_outputs[:, 0] >= target_min[0]) &
                     (final_outputs[:, 0] <= target_max[0]))
    in_range_dim1 = ((final_outputs[:, 1] >= target_min[1]) &
                     (final_outputs[:, 1] <= target_max[1]))
    in_range_both = (in_range_dim0 & in_range_dim1).float().mean()

    print(f"\nOutput statistics:")
    print(f"  Dim 0: [{final_outputs[:, 0].min():.4f}, {final_outputs[:, 0].max():.4f}] "
          f"(target: [{target_min[0]:.2f}, {target_max[0]:.2f}])")
    print(f"  Dim 1: [{final_outputs[:, 1].min():.4f}, {final_outputs[:, 1].max():.4f}] "
          f"(target: [{target_min[1]:.2f}, {target_max[1]:.2f}])")
    print(f"\nSamples in range (both dims): {100*in_range_both:.1f}%")
    print(f"Samples in range (dim 0): {100*in_range_dim0.float().mean():.1f}%")
    print(f"Samples in range (dim 1): {100*in_range_dim1.float().mean():.1f}%")

output_dir = Path(__file__).parent.parent / "checkpoints"
output_dir.mkdir(exist_ok=True)
save_path = output_dir / "simple_mlp_snn.pth"

torch.save(model.state_dict(), save_path)

print(f"\nModel saved to: {save_path}")
print("="*60)