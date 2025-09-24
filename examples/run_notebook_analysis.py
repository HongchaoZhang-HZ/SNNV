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
print("SNN Decomposition Analysis - Notebook Verification")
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

print("\n1. Model Architecture:")
print("-" * 70)
print(f"Container: {container}")
print(f"LIF Layers: {container.lif_indices}")

print("\n2. Sample Input Space:")
print("-" * 70)

np.random.seed(42)
torch.manual_seed(42)

n_samples = 100
x1 = np.random.uniform(-2, 2, n_samples)
x2 = np.random.uniform(-2, 2, n_samples)
input_samples = torch.tensor(np.column_stack([x1, x2]), dtype=torch.float32)

print(f"Generated {n_samples} samples in input space [-2, 2]^2")

with torch.no_grad():
    outputs = model(input_samples)

target_range = [[-0.5, 0.01], [0, 0.3]]
in_range_dim0 = (outputs[:, 0] >= target_range[0][0]) & (outputs[:, 0] <= target_range[0][1])
in_range_dim1 = (outputs[:, 1] >= target_range[1][0]) & (outputs[:, 1] <= target_range[1][1])
in_range = in_range_dim0 & in_range_dim1

print(f"Output range: [{outputs[:, 0].min():.3f}, {outputs[:, 0].max():.3f}] x [{outputs[:, 1].min():.3f}, {outputs[:, 1].max():.3f}]")
print(f"Samples within target range: {in_range.sum().item()}/{n_samples} ({100*in_range.float().mean():.1f}%)")

print("\n3. Run Decomposition Engine:")
print("-" * 70)

engine = DecompositionEngine(container)

all_decompositions = []
for i, sample in enumerate(input_samples):
    decomposed = engine.decompose(sample, record_membrane=False)
    all_decompositions.append(decomposed)

print(f"Decomposed {len(all_decompositions)} samples")

print("\n4. Collect and Identify Unique Spiking Patterns:")
print("-" * 70)

def extract_spiking_pattern_signature(decomposed_layers):
    signatures = []
    for idx, layer in decomposed_layers.items():
        if layer.is_spiking and layer.spiking_pattern is not None:
            pattern = layer.spiking_pattern.to_dense().cpu()
            signatures.append(pattern.flatten())

    if len(signatures) == 0:
        return None

    return torch.cat(signatures)

pattern_signatures = []
for decomp in all_decompositions:
    sig = extract_spiking_pattern_signature(decomp)
    if sig is not None:
        pattern_signatures.append(sig)

pattern_tensor = torch.stack(pattern_signatures)
print(f"Pattern tensor shape: {pattern_tensor.shape}")
print(f"Each pattern has {pattern_tensor.shape[1]} elements (8 neurons × 25 timesteps)")

unique_patterns = torch.unique(pattern_tensor, dim=0)
print(f"\n{'='*70}")
print(f"Number of unique spiking patterns: {len(unique_patterns)}")
print(f"Total samples: {len(pattern_signatures)}")
print(f"Compression ratio: {len(unique_patterns)}/{len(pattern_signatures)} = {100*len(unique_patterns)/len(pattern_signatures):.1f}%")
print(f"{'='*70}")

print("\n5. Pattern Analysis per Layer:")
print("-" * 70)

lif_layers = engine.get_lif_layers()
for idx in sorted(lif_layers.keys()):
    layer_patterns = []
    for decomp in all_decompositions:
        if idx in decomp and decomp[idx].spiking_pattern is not None:
            pattern = decomp[idx].spiking_pattern.to_dense().cpu().flatten()
            layer_patterns.append(pattern)

    if layer_patterns:
        layer_tensor = torch.stack(layer_patterns)
        unique_layer_patterns = torch.unique(layer_tensor, dim=0)

        layer_info = container[idx]
        print(f"\nLayer {idx} ({layer_info['name']}):")
        print(f"  Pattern shape: {layer_patterns[0].shape}")
        print(f"  Unique patterns: {len(unique_layer_patterns)}")
        print(f"  Sparsity: {100 - 100*layer_tensor.float().mean():.1f}%")

print("\n" + "="*70)
print("Analysis Complete")
print("="*70)