"""
Compare membrane potentials between explicit and symbolic propagation
"""
import sys
sys.path.insert(0, '.')
import torch
import numpy as np
from snn_regressor_sin import SNNRegressor, encode_first_to_fire

# Load model
model = SNNRegressor(beta=0.9, num_steps=25)
checkpoint = torch.load('../checkpoints/snn_regressor_final.pth', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Test with input [0.0, 0.0]
x = torch.tensor([[0.0, 0.0]]).float()
encoded = encode_first_to_fire(x, num_steps=25)

print('Input spikes:')
for t in range(25):
    spikes = encoded[:, :, t]
    if spikes.sum() > 0:
        print(f'  t={t}: {spikes}')

print('\nLIF1 dynamics (explicit simulation):')
mem1 = model.lif1.init_leaky()
fc1_weight = model.fc1.weight.detach().numpy()
fc1_bias = model.fc1.bias.detach().numpy()

print(f'  fc1 weight shape: {fc1_weight.shape}')
print(f'  fc1 bias shape: {fc1_bias.shape}')
print(f'  beta: {model.beta}')
print(f'  threshold: {model.lif1.threshold}')

# Simulate first few timesteps
for t in range(15):
    x_t = encoded[:, :, t]
    cur1 = model.fc1(x_t)
    spk1, mem1 = model.lif1(cur1, mem1)

    print(f't={t}:')
    print(f'  input: {x_t.squeeze().numpy()}')
    print(f'  current (fc1 output): min={cur1.min().item():.4f}, max={cur1.max().item():.4f}, mean={cur1.mean().item():.4f}')
    print(f'  membrane: min={mem1.min().item():.4f}, max={mem1.max().item():.4f}, mean={mem1.mean().item():.4f}')
    print(f'  spikes: {spk1.sum().item():.0f}')
