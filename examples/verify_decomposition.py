import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import snntorch as snn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import SNNContainer, DecompositionEngine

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

        for t in range(time_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            out = self.fc2(spk1)
            spk_rec.append(out)

        avg_output = torch.stack(spk_rec).mean(dim=0)

        if not batch_mode:
            avg_output = avg_output.squeeze(0)

        return avg_output

print("="*70)
print("Verification: Actual Network Activations vs Decomposition Engine")
print("="*70)

model_path = Path(__file__).parent.parent / "checkpoints" / "simple_mlp_snn.pth"

model = SimpleMLP()
model.load_state_dict(torch.load(model_path))
model.eval()

container = SNNContainer(
    model=model,
    encoding_scheme="first-to-fire",
    time_steps=25
)

engine = DecompositionEngine(container)

np.random.seed(42)
torch.manual_seed(42)

n_samples = 5
x1 = np.random.uniform(-2, 2, n_samples)
x2 = np.random.uniform(-2, 2, n_samples)
input_samples = torch.tensor(np.column_stack([x1, x2]), dtype=torch.float32)

print(f"\nTesting with {n_samples} samples:")
print(input_samples)

print("\n" + "="*70)
print("Step 1: Collect actual network spiking patterns")
print("="*70)

actual_spikes_list = []

with torch.no_grad():
    for i, sample in enumerate(input_samples):
        spk_rec = []
        mem1 = model.lif1.init_leaky()

        for t in range(25):
            cur1 = model.fc1(sample)
            spk1, mem1 = model.lif1(cur1, mem1)
            spk_rec.append(spk1)

        actual_spikes = torch.stack(spk_rec)
        actual_spikes_list.append(actual_spikes)

        print(f"\nSample {i}: {sample.numpy()}")
        print(f"  Actual spikes shape: {actual_spikes.shape}")
        print(f"  Total spikes: {actual_spikes.sum().item()}")
        print(f"  Spike rate: {actual_spikes.float().mean():.3f}")
        print(f"  First 3 timesteps spikes:\n{actual_spikes[:3]}")

print("\n" + "="*70)
print("Step 2: Run decomposition engine")
print("="*70)

decomp_spikes_list = []

for i, sample in enumerate(input_samples):
    decomposed = engine.decompose(sample, record_membrane=False)

    lif_layer = decomposed[1]
    decomp_spikes = lif_layer.spiking_pattern.to_dense()
    decomp_spikes_list.append(decomp_spikes)

    print(f"\nSample {i}: {sample.numpy()}")
    print(f"  Decomp spikes shape: {decomp_spikes.shape}")
    print(f"  Total spikes: {decomp_spikes.sum().item()}")
    print(f"  Spike rate: {decomp_spikes.float().mean():.3f}")
    print(f"  First 3 timesteps spikes:\n{decomp_spikes[:3]}")

print("\n" + "="*70)
print("Step 3: Compare actual vs decomposition")
print("="*70)

for i in range(n_samples):
    actual = actual_spikes_list[i].bool()
    decomp = decomp_spikes_list[i].bool()

    matches = (actual == decomp).all()
    match_rate = (actual == decomp).float().mean()

    print(f"\nSample {i}:")
    print(f"  Exact match: {matches}")
    print(f"  Match rate: {100*match_rate:.1f}%")

    if not matches:
        diff = (actual != decomp).sum().item()
        print(f"  Differences: {diff} out of {actual.numel()} elements")

        print(f"\n  Actual spikes per neuron: {actual.sum(dim=0).tolist()}")
        print(f"  Decomp spikes per neuron: {decomp.sum(dim=0).tolist()}")

print("\n" + "="*70)
print("Step 4: Check unique patterns")
print("="*70)

actual_patterns = torch.stack([s.flatten() for s in actual_spikes_list])
decomp_patterns = torch.stack([s.flatten() for s in decomp_spikes_list])

actual_unique = torch.unique(actual_patterns, dim=0)
decomp_unique = torch.unique(decomp_patterns, dim=0)

print(f"\nActual network:")
print(f"  Pattern tensor shape: {actual_patterns.shape}")
print(f"  Unique patterns: {len(actual_unique)}")

print(f"\nDecomposition engine:")
print(f"  Pattern tensor shape: {decomp_patterns.shape}")
print(f"  Unique patterns: {len(decomp_unique)}")

print("\n" + "="*70)
print("Conclusion")
print("="*70)

if len(actual_unique) == len(decomp_unique) == 1:
    print("\nBoth actual network and decomposition engine produce 1 unique pattern.")
    print("This confirms the network itself collapses all inputs to the same pattern.")
elif len(actual_unique) > 1 and len(decomp_unique) == 1:
    print("\nActual network produces multiple patterns, but decomposition shows only 1.")
    print("This indicates an issue with the decomposition engine encoding!")
else:
    print(f"\nActual unique patterns: {len(actual_unique)}")
    print(f"Decomp unique patterns: {len(decomp_unique)}")

print("="*70)