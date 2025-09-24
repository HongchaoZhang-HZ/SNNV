import torch
import torch.nn as nn
import snntorch as snn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import SNNContainer, DecompositionEngine

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
        self.fc2 = nn.Linear(8, 2)

model_path = Path(__file__).parent.parent / "checkpoints" / "simple_mlp_snn.pth"
model = SimpleMLP()
model.load_state_dict(torch.load(model_path))
model.eval()

sample = torch.tensor([-0.5018, -1.3760])

print("="*70)
print("Debugging LIF dynamics: Actual vs Manual")
print("="*70)

print(f"\nInput: {sample}")

with torch.no_grad():
    current = model.fc1(sample)
    print(f"\nfc1 output (current): {current}")
    print(f"Current shape: {current.shape}")

print("\n" + "="*70)
print("Actual SNNTorch LIF")
print("="*70)

beta = 0.9
threshold = 1.0

with torch.no_grad():
    mem = model.lif1.init_leaky()

    print(f"\nInitial membrane: {mem}")

    actual_spikes = []
    actual_mems = []

    for t in range(5):
        cur = model.fc1(sample)
        spk, mem = model.lif1(cur, mem)

        actual_spikes.append(spk)
        actual_mems.append(mem.clone())

        print(f"\nt={t}:")
        print(f"  Current: {cur}")
        print(f"  Membrane (returned): {mem}")
        print(f"  Spike: {spk}")
        print(f"  Membrane - threshold*spike: {mem - threshold * spk}")

print("\n" + "="*70)
print("Manual LIF (our implementation)")
print("="*70)

with torch.no_grad():
    current = model.fc1(sample)
    membrane = torch.zeros(8)

    print(f"\nInitial membrane: {membrane}")

    manual_spikes = []
    manual_mems = []

    for t in range(5):
        membrane = beta * membrane + current
        spikes = (membrane >= threshold).float()
        membrane = membrane - spikes * threshold

        manual_spikes.append(spikes)
        manual_mems.append(membrane.clone())

        print(f"\nt={t}:")
        print(f"  Current: {current}")
        print(f"  Spike: {spikes}")
        print(f"  Membrane after: {membrane}")

print("\n" + "="*70)
print("Comparison")
print("="*70)

for t in range(5):
    match = (actual_spikes[t] == manual_spikes[t]).all()
    mem_match = torch.allclose(actual_mems[t], manual_mems[t])

    print(f"\nt={t}:")
    print(f"  Spikes match: {match}")
    print(f"  Membrane match: {mem_match}")

    if not match:
        print(f"  Actual spikes:  {actual_spikes[t]}")
        print(f"  Manual spikes:  {manual_spikes[t]}")

    if not mem_match:
        print(f"  Actual membrane:  {actual_mems[t]}")
        print(f"  Manual membrane:  {manual_mems[t]}")
        print(f"  Difference: {actual_mems[t] - manual_mems[t]}")

print("\n" + "="*70)