# Train SNN to learn f(x) = 2*sin(x) using snntorch with first-to-fire encoding

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import os


torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Generate training data for f(x) = 2*sin(x) + noise
x_train = np.linspace(-4 * np.pi, 4 * np.pi, 10000).reshape(-1, 1)
y_train = 2 * np.sin(x_train) + 0.1 * np.random.randn(len(x_train), 1)

# Generate test data
x_test = np.linspace(-4 * np.pi, 4 * np.pi, 1000).reshape(-1, 1)
y_test = 2 * np.sin(x_test)

# Convert to PyTorch tensors
x_train_tensor = torch.FloatTensor(x_train).to(device)
y_train_tensor = torch.FloatTensor(y_train).to(device)
x_test_tensor = torch.FloatTensor(x_test).to(device)
y_test_tensor = torch.FloatTensor(y_test).to(device)

# Create DataLoader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Network parameters
num_inputs = 1
num_hidden = 10  
num_outputs = 1
num_steps = 25  

# LIF neuron parameters
beta = 0.9  # Back to 0.9 for reasonable decay  

# Define the SNN model with first-to-fire encoding
class FirstToFireSNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Initialize layers - use larger weights to ensure spiking
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        nn.init.uniform_(self.fc1.weight, -2.0, 2.0)  # Larger initial weights
        nn.init.uniform_(self.fc1.bias, -1.0, 1.0)
        
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), threshold=1.0)
        
        self.fc2 = nn.Linear(num_hidden, num_hidden)
        nn.init.uniform_(self.fc2.weight, -1.0, 1.0)
        nn.init.uniform_(self.fc2.bias, -0.5, 0.5)
        
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), threshold=1.0)
        
        self.fc3 = nn.Linear(num_hidden, num_outputs)
        nn.init.uniform_(self.fc3.weight, -1.0, 1.0)
        nn.init.uniform_(self.fc3.bias, -0.5, 0.5)
        
        self.lif3 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), threshold=1.0, output=True)
        
        # Learnable output scaling (applied in gradient-friendly way)
        self.output_scale = nn.Parameter(torch.tensor([0.1]))
        self.output_bias = nn.Parameter(torch.tensor([0.0]))
    
    def forward(self, x):
        """
        Forward pass using membrane potential and spike rate encoding
        Returns scaled output and first spike times
        """
        # Normalize input to reasonable range for spiking
        # Input is ~[-12.56, 12.56], normalize to [-1, 1]
        x_norm = x / (4 * np.pi)
        
        # Initialize hidden states
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        
        # Record spikes over time
        spk_rec = []
        mem_rec = []
        
        # Simulate over time steps
        for step in range(num_steps):
            cur1 = self.fc1(x_norm)  # Use normalized input!
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)
            
            spk_rec.append(spk3)
            mem_rec.append(mem3)
        
        # Stack recordings
        spk_rec = torch.stack(spk_rec, dim=0)  # [num_steps, batch_size, num_outputs]
        mem_rec = torch.stack(mem_rec, dim=0)  # [num_steps, batch_size, num_outputs]
        
        # Use spike count (rate coding) - simpler and more stable
        spike_count = spk_rec.sum(dim=0)  # [batch_size, num_outputs]
        
        # Add membrane potential for richer representation
        final_mem = mem_rec[-1]
        
        # Combine with learnable parameters
        raw_output = spike_count + 0.2 * final_mem
        
        # Apply learnable scaling (THIS IS IN THE COMPUTATIONAL GRAPH!)
        output = raw_output * self.output_scale + self.output_bias
        
        # For visualization: calculate actual first spike times (no gradients)
        with torch.no_grad():
            spike_times = torch.zeros(x.size(0), num_outputs, device=x.device)
            has_spiked = torch.zeros(x.size(0), num_outputs, dtype=torch.bool, device=x.device)
            
            for step in range(num_steps):
                new_spikes = spk_rec[step].bool() & ~has_spiked
                spike_times[new_spikes] = step + 1
                has_spiked = has_spiked | spk_rec[step].bool()
            
            spike_times[~has_spiked] = num_steps + 1
        
        return output, spike_times

# Initialize the network
model = FirstToFireSNN().to(device)
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Moderate learning rate
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15, verbose=True)

# Training loop
num_epochs = 150  # More epochs for convergence
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

# Create directory for saving models
os.makedirs('trained_models', exist_ok=True)

def calculate_accuracy(predictions, targets, tolerance=0.15):
    """
    Calculate percentage of predictions within tolerance of target values
    tolerance: fraction of target range (default 0.15 means within 15% of range)
    """
    target_range = targets.max() - targets.min()
    abs_tolerance = tolerance * target_range
    correct = torch.abs(predictions - targets) <= abs_tolerance
    accuracy = (correct.float().mean() * 100).item()
    return accuracy

print("\nStarting training...")
print("Checking initial network state...")

# Check if neurons are spiking
model.eval()
with torch.no_grad():
    test_out, test_spikes = model(x_train_tensor[:10])
    print(f"Initial output range: [{test_out.min():.4f}, {test_out.max():.4f}]")
    print(f"Initial spike times: {test_spikes[:3].flatten()}")
    print(f"Target range: [{y_train_tensor.min():.4f}, {y_train_tensor.max():.4f}]")

# Progress bar for epochs
epoch_pbar = tqdm(range(num_epochs), desc="Training Progress", unit="epoch")

for epoch in epoch_pbar:
    model.train()
    epoch_loss = 0
    
    # Progress bar for batches
    batch_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False, unit="batch")
    
    for batch_x, batch_y in batch_pbar:
        # Forward pass (scaling is now inside model)
        output, _ = model(batch_x)
        
        # Compute loss directly
        loss = criterion(output, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        epoch_loss += loss.item()
        
        # Update batch progress bar
        batch_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_train_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Evaluate on training subset
    model.eval()
    with torch.no_grad():
        train_sample_output, _ = model(x_train_tensor[:1000])
        train_acc = calculate_accuracy(train_sample_output, y_train_tensor[:1000])
        train_accuracies.append(train_acc)
    
    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_output, _ = model(x_test_tensor)
        test_loss = criterion(test_output, y_test_tensor).item()
        test_acc = calculate_accuracy(test_output, y_test_tensor)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
    
    # Learning rate scheduling
    scheduler.step(test_loss)
    
    # Update epoch progress bar with learned scale parameter
    current_scale = model.output_scale.item()
    current_bias = model.output_bias.item()
    epoch_pbar.set_postfix({
        'train_loss': f'{avg_train_loss:.4f}',
        'test_loss': f'{test_loss:.4f}',
        'train_acc': f'{train_acc:.1f}%',
        'test_acc': f'{test_acc:.1f}%',
        'scale': f'{current_scale:.3f}',
        'bias': f'{current_bias:.3f}'
    })
    
    # Save checkpoint every 50 epochs
    if (epoch + 1) % 50 == 0:
        checkpoint_path = f'trained_models/snn_2sinx_epoch_{epoch+1}.pth'
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': avg_train_loss,
            'test_loss': test_loss,
            'train_acc': train_acc,
            'test_acc': test_acc,
        }, checkpoint_path)
        tqdm.write(f"Checkpoint saved: {checkpoint_path}")

print("\n\nTraining completed!")
print(f"Final Train Accuracy: {train_accuracies[-1]:.2f}%")
print(f"Final Test Accuracy: {test_accuracies[-1]:.2f}%")

# Final evaluation and visualization
model.eval()
with torch.no_grad():
    predictions, spike_times = model(x_test_tensor)

# Convert to numpy for plotting
x_test_np = x_test_tensor.cpu().numpy()
y_test_np = y_test_tensor.cpu().numpy()
predictions_np = predictions.cpu().numpy()

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Predictions vs Ground Truth
axes[0, 0].plot(x_test_np, y_test_np, 'b-', label='Ground Truth: 2sin(x)', alpha=0.7)
axes[0, 0].plot(x_test_np, predictions_np, 'r--', label='SNN Prediction', alpha=0.7)
axes[0, 0].set_xlabel('x')
axes[0, 0].set_ylabel('y')
axes[0, 0].set_title('SNN Predictions vs Ground Truth')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Error
error = predictions_np - y_test_np
axes[0, 1].plot(x_test_np, error, 'g-', alpha=0.7)
axes[0, 1].set_xlabel('x')
axes[0, 1].set_ylabel('Error')
axes[0, 1].set_title('Prediction Error')
axes[0, 1].grid(True)

# Plot 3: Training and Test Metrics
ax3 = axes[1, 0]
ax3_twin = ax3.twinx()

# Plot losses
line1 = ax3.plot(train_losses, 'b-', label='Train Loss', alpha=0.7)
line2 = ax3.plot(test_losses, 'r-', label='Test Loss', alpha=0.7)
ax3.set_xlabel('Epoch')
ax3.set_ylabel('MSE Loss', color='b')
ax3.tick_params(axis='y', labelcolor='b')
ax3.set_yscale('log')
ax3.grid(True, alpha=0.3)

# Plot accuracies on twin axis
line3 = ax3_twin.plot(train_accuracies, 'c--', label='Train Acc', alpha=0.7)
line4 = ax3_twin.plot(test_accuracies, 'm--', label='Test Acc', alpha=0.7)
ax3_twin.set_ylabel('Accuracy (%)', color='m')
ax3_twin.tick_params(axis='y', labelcolor='m')
ax3_twin.set_ylim([0, 100])

# Combine legends
lines = line1 + line2 + line3 + line4
labels = [l.get_label() for l in lines]
ax3.legend(lines, labels, loc='best')
ax3.set_title('Training Metrics: Loss & Accuracy')

# Plot 4: Spike Times Heatmap
spike_times_np = spike_times.cpu().numpy()
im = axes[1, 1].scatter(x_test_np, spike_times_np, c=spike_times_np, cmap='viridis', alpha=0.6)
axes[1, 1].set_xlabel('x')
axes[1, 1].set_ylabel('First Spike Time (steps)')
axes[1, 1].set_title('First-to-Fire Spike Times')
plt.colorbar(im, ax=axes[1, 1])
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('snn_training_results.png', dpi=300, bbox_inches='tight')
print("\nResults saved to 'snn_training_results.png'")
plt.show()

# Save the final trained model with complete information
final_model_path = 'trained_models/snn_2sinx_final_model.pth'
torch.save({
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_losses': train_losses,
    'test_losses': test_losses,
    'train_accuracies': train_accuracies,
    'test_accuracies': test_accuracies,
    'model_architecture': {
        'num_inputs': num_inputs,
        'num_hidden': num_hidden,
        'num_outputs': num_outputs,
        'num_steps': num_steps,
        'beta': beta
    }
}, final_model_path)
print(f"Final model saved to '{final_model_path}'")

# Also save just the model weights for easy loading
weights_path = 'trained_models/snn_2sinx_weights.pth'
torch.save(model.state_dict(), weights_path)
print(f"Model weights saved to '{weights_path}'")

# Print final statistics
final_mse = test_losses[-1]
final_rmse = np.sqrt(final_mse)
print(f"\n{'='*50}")
print(f"FINAL STATISTICS")
print(f"{'='*50}")
print(f"Final Train Loss (MSE): {train_losses[-1]:.4f}")
print(f"Final Test Loss (MSE):  {final_mse:.4f}")
print(f"Final Test RMSE:        {final_rmse:.4f}")
print(f"Final Train Accuracy:   {train_accuracies[-1]:.2f}%")
print(f"Final Test Accuracy:    {test_accuracies[-1]:.2f}%")
print(f"{'='*50}")

