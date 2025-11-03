# written by Aarij Atiq. Last updated: Oct 17, 2025
# Train SNN to learn f(x1, x2) = sin(x1) + 2*sin(x2 - 0.5) using snntorch with first-to-fire encoding
# Architecture: [2 x 8 x 1] with 4 time steps - first-to-fire configuration


import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import os
import re
from glob import glob


torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Generate training data for f(x1, x2) = sin(x1) + 2*sin(x2 - 0.5) + noise
n_train_samples = 10000
x1_train = np.random.uniform(-2 * np.pi, 2 * np.pi, n_train_samples)
x2_train = np.random.uniform(-2 * np.pi, 2 * np.pi, n_train_samples)
x_train = np.column_stack([x1_train, x2_train])

# y = sin(x1) + 2*sin(x2 - 0.5) with 0.01*randn noise
y_train = (np.sin(x1_train) + 2 * np.sin(x2_train - 0.5) + 0.01 * np.random.randn(n_train_samples)).reshape(-1, 1)

# Generate test data (grid for visualization)
n_test_samples = 2000
x1_test = np.random.uniform(-2 * np.pi, 2 * np.pi, n_test_samples)
x2_test = np.random.uniform(-2 * np.pi, 2 * np.pi, n_test_samples)
x_test = np.column_stack([x1_test, x2_test])
y_test = (np.sin(x1_test) + 2 * np.sin(x2_test - 0.5)).reshape(-1, 1)

# Convert to PyTorch tensors
x_train_tensor = torch.FloatTensor(x_train).to(device)
y_train_tensor = torch.FloatTensor(y_train).to(device)
x_test_tensor = torch.FloatTensor(x_test).to(device)
y_test_tensor = torch.FloatTensor(y_test).to(device)

# Create DataLoader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Network parameters - Architecture: [2 x 8 x 1]
num_inputs = 2
num_hidden = 8  
num_outputs = 1
num_steps = 4  # Number of time steps for simulation

# LIF neuron parameters
# Increase beta to retain membrane potential longer across 3 steps
beta = 0.95  # Membrane potential decay rate

# Define the SNN model with first-to-fire encoding
class FirstToFireSNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Architecture: [2 x 8 x 1]
        # Hidden layer: 2 -> 8
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), threshold=1.0)

        # Output layer: 8 -> 1
        self.fc_out = nn.Linear(num_hidden, num_outputs)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), threshold=1.0)

        # Learnable output scaling for better fitting
        self.output_scale = nn.Parameter(torch.tensor([1.0]))
        self.output_bias = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        """
        Forward pass using first-to-fire encoding
        Returns output based on first spike times and spike times for visualization
        """
        # Normalize input to reasonable range for spiking
        # Input is ~[-2π, 2π], normalize to appropriate range
        x_norm = x / (2 * np.pi)

        # Initialize hidden states
        mem1 = self.lif1.init_leaky()
        mem_out = self.lif_out.init_leaky()

        # Record spikes and first spike times
        spk_rec = []

        # Track first spike times for output layer (for first-to-fire encoding)
        first_spike_time = torch.full((x.size(0), num_outputs), num_steps + 1.0,
                                      dtype=torch.float32, device=x.device)
        has_spiked = torch.zeros((x.size(0), num_outputs), dtype=torch.bool, device=x.device)

        # Simulate over time steps
        for step in range(num_steps):
            cur1 = self.fc1(x_norm)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur_out = self.fc_out(spk1)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)

            spk_rec.append(spk_out)

            # Record first spike time (gradient-friendly)
            new_spike_mask = spk_out.bool() & ~has_spiked
            first_spike_time = torch.where(
                new_spike_mask,
                torch.full_like(first_spike_time, float(step + 1)),
                first_spike_time
            )
            has_spiked = has_spiked | spk_out.bool()

        # Stack recordings
        spk_rec = torch.stack(spk_rec, dim=0)  # [num_steps, batch_size, num_outputs]

        # First-to-fire encoding: convert spike time to output value
        normalized_time = first_spike_time / (num_steps + 1)
        time_based_output = 1.0 - normalized_time  # Earlier spike = higher value

        # Also use spike count for robustness
        spike_count = spk_rec.sum(dim=0)  # [batch_size, num_outputs]

        # Combine both encodings
        raw_output = time_based_output * 0.7 + spike_count * 0.3

        # Apply learnable scaling
        output = raw_output * self.output_scale + self.output_bias

        return output, first_spike_time

# Initialize the network
model = FirstToFireSNN().to(device)
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

# Training loop
# Train longer to improve convergence with compact 2x8x1 model
num_epochs = 200
# Gradient accumulation to effectively increase gradient steps without changing batch size
accum_steps = 4
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

# Create directory for saving models
os.makedirs('trained_models', exist_ok=True)

# Build a naming scheme that reflects model parameters
def make_model_tag():
    arch = f"{num_inputs}x{num_hidden}x{num_outputs}"
    return f"arch-{arch}_T{num_steps}_beta{beta:.2f}"

model_tag = make_model_tag()

# Plot and model filenames
final_model_path = f"trained_models/snn_{model_tag}_final.pth"
weights_path = f"trained_models/snn_{model_tag}_weights.pth"
checkpoint_tmpl = f"trained_models/snn_{model_tag}_epoch_{{epoch}}.pth"
checkpoint_glob = checkpoint_tmpl.format(epoch='*')
plot3d_path = f"snn_3d_comparison_{model_tag}.png"
train_plot_path = f"snn_training_results_{model_tag}.png"
start_epoch = 0
start_epoch = 0
if os.path.exists(final_model_path):
    print(f"\n{'='*50}")
    print("Found existing trained model!")
    print(f"{'='*50}")
    checkpoint = torch.load(final_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    train_losses = checkpoint.get('train_losses', [])
    test_losses = checkpoint.get('test_losses', [])
    train_accuracies = checkpoint.get('train_accuracies', [])
    test_accuracies = checkpoint.get('test_accuracies', [])
    print(f"Loaded model from epoch {start_epoch}")
    print(f"Previous Train Accuracy: {train_accuracies[-1]:.2f}%" if train_accuracies else "N/A")
    print(f"Previous Test Accuracy: {test_accuracies[-1]:.2f}%" if test_accuracies else "N/A")
    print(f"{'='*50}\n")
    
    # Ask user if they want to continue training or just visualize
    skip_training = True  # Set to False to continue training
    if skip_training:
        print("Skipping training, loading model for visualization only...\n")
        num_epochs = start_epoch  # Don't train more
else:
    print("\nNo existing model found. Checking for checkpoints...\n")
    # Try to resume from the latest checkpoint
    ckpts = sorted(glob(checkpoint_glob))
    if ckpts:
        # Extract epoch numbers and pick the latest
        def extract_epoch(path):
            m = re.search(r"epoch_(\\d+)\\.pth$", path)
            return int(m.group(1)) if m else -1
        ckpts = sorted(ckpts, key=extract_epoch)
        latest = ckpts[-1]
        print(f"Found checkpoint: {latest}. Resuming...")
        checkpoint = torch.load(latest, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        print(f"Resumed from epoch {start_epoch}")
        skip_training = False
    else:
        print("No checkpoints found. Starting fresh training...\n")
        skip_training = False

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
    print(f"Initial spike times (first 3 samples): {test_spikes[:3].flatten()}")
    print(f"Target range: [{y_train_tensor.min():.4f}, {y_train_tensor.max():.4f}]")
    print(f"Function: y = sin(x1) + 2*sin(x2 - 0.5)")

# Progress bar for epochs
if not skip_training:
    epoch_pbar = tqdm(range(start_epoch, num_epochs), desc="Training Progress", unit="epoch")
else:
    epoch_pbar = []

best_val = float('inf')
patience = 30
patience_count = 0

for epoch in epoch_pbar:
    model.train()
    epoch_loss = 0
    
    # Progress bar for batches
    batch_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False, unit="batch")
    
    for bidx, (batch_x, batch_y) in enumerate(batch_pbar):
        # Forward pass (scaling is now inside model)
        output, _ = model(batch_x)
        
        # Compute loss directly
        loss = criterion(output, batch_y)
        
        # Normalize loss by accumulation steps
        (loss / accum_steps).backward()
        
        # Step optimizer every accum_steps or on last batch
        if (bidx + 1) % accum_steps == 0 or (bidx + 1) == len(train_loader):
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        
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

    # Early stopping check
    if test_loss + 1e-4 < best_val:
        best_val = test_loss
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= patience:
            tqdm.write(f"Early stopping at epoch {epoch+1} (best val: {best_val:.4f})")
            break
    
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
    if (epoch + 1) % 10 == 0:
        checkpoint_path = checkpoint_tmpl.format(epoch=epoch + 1)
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

# ============================================================================
# 3D SURFACE PLOTS: Ideal vs SNN Output
# ============================================================================
print("\nGenerating 3D surface plots...")

# Create a grid for smooth surface plotting
n_grid = 50
x1_grid = np.linspace(-2 * np.pi, 2 * np.pi, n_grid)
x2_grid = np.linspace(-2 * np.pi, 2 * np.pi, n_grid)
X1_mesh, X2_mesh = np.meshgrid(x1_grid, x2_grid)

# Compute ideal output on the grid
Y_ideal = np.sin(X1_mesh) + 2 * np.sin(X2_mesh - 0.5)

# Compute SNN output on the grid
x_grid_flat = np.column_stack([X1_mesh.flatten(), X2_mesh.flatten()])
x_grid_tensor = torch.FloatTensor(x_grid_flat).to(device)
with torch.no_grad():
    y_snn_flat, _ = model(x_grid_tensor)
Y_snn = y_snn_flat.cpu().numpy().reshape(n_grid, n_grid)

# Create 3D plots
fig_3d = plt.figure(figsize=(18, 7))

# Plot 1: Ideal Function
ax1 = fig_3d.add_subplot(131, projection='3d')
surf1 = ax1.plot_surface(X1_mesh, X2_mesh, Y_ideal, cmap='viridis', 
                         alpha=0.9, edgecolor='none', linewidth=0, antialiased=True)
ax1.set_xlabel('x1', fontsize=10)
ax1.set_ylabel('x2', fontsize=10)
ax1.set_zlabel('y', fontsize=10)
ax1.set_title('Ideal: y = sin(x1) + 2sin(x2 - 0.5)', fontsize=12, fontweight='bold')
ax1.view_init(elev=20, azim=45)
fig_3d.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)

# Plot 2: SNN Output
ax2 = fig_3d.add_subplot(132, projection='3d')
surf2 = ax2.plot_surface(X1_mesh, X2_mesh, Y_snn, cmap='plasma', 
                         alpha=0.9, edgecolor='none', linewidth=0, antialiased=True)
ax2.set_xlabel('x1', fontsize=10)
ax2.set_ylabel('x2', fontsize=10)
ax2.set_zlabel('y', fontsize=10)
ax2.set_title('SNN Output (First-to-Fire)', fontsize=12, fontweight='bold')
ax2.view_init(elev=20, azim=45)
fig_3d.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)

# Plot 3: Error Surface
ax3 = fig_3d.add_subplot(133, projection='3d')
Y_error = Y_snn - Y_ideal
surf3 = ax3.plot_surface(X1_mesh, X2_mesh, Y_error, cmap='coolwarm', 
                         alpha=0.9, edgecolor='none', linewidth=0, antialiased=True)
ax3.set_xlabel('x1', fontsize=10)
ax3.set_ylabel('x2', fontsize=10)
ax3.set_zlabel('Error', fontsize=10)
ax3.set_title('Prediction Error', fontsize=12, fontweight='bold')
ax3.view_init(elev=20, azim=45)
fig_3d.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5)

plt.tight_layout()
plt.savefig(plot3d_path, dpi=300, bbox_inches='tight')
print(f"3D plots saved to '{plot3d_path}'")

# Calculate error statistics
mse_3d = np.mean(Y_error**2)
rmse_3d = np.sqrt(mse_3d)
max_error = np.max(np.abs(Y_error))
print(f"\n3D Surface Evaluation:")
print(f"  MSE:        {mse_3d:.4f}")
print(f"  RMSE:       {rmse_3d:.4f}")
print(f"  Max Error:  {max_error:.4f}")

# ============================================================================
# ORIGINAL 2D PLOTS
# ============================================================================

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Predictions vs Ground Truth (scatter plot for 2D input)
axes[0, 0].scatter(y_test_np, predictions_np, alpha=0.3, s=5)
axes[0, 0].plot([y_test_np.min(), y_test_np.max()], [y_test_np.min(), y_test_np.max()], 
                'r--', label='Perfect Prediction', linewidth=2)
axes[0, 0].set_xlabel('Ground Truth: sin(x1) + 2sin(x2-0.5)')
axes[0, 0].set_ylabel('SNN Prediction')
axes[0, 0].set_title('SNN Predictions vs Ground Truth')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Error Distribution
error = predictions_np - y_test_np
axes[0, 1].hist(error, bins=50, alpha=0.7, color='green', edgecolor='black')
axes[0, 1].set_xlabel('Prediction Error')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title(f'Error Distribution (Mean: {error.mean():.4f}, Std: {error.std():.4f})')
axes[0, 1].grid(True, alpha=0.3)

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

# Plot 4: First-to-Fire Spike Times Distribution
spike_times_np = spike_times.cpu().numpy().flatten()
axes[1, 1].hist(spike_times_np, bins=num_steps+2, alpha=0.7, color='purple', edgecolor='black')
axes[1, 1].set_xlabel('First Spike Time (steps)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('First-to-Fire Spike Times Distribution')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axvline(spike_times_np.mean(), color='r', linestyle='--', 
                   label=f'Mean: {spike_times_np.mean():.2f}')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(train_plot_path, dpi=300, bbox_inches='tight')
print(f"\nResults saved to '{train_plot_path}'")
# plt.show()  # Comment out to avoid blocking
plt.close('all')

# Save the final trained model with complete information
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
        'beta': beta,
        'architecture': '[2 x 8 x 1]',
        'encoding': 'first-to-fire',
        'function': 'y = sin(x1) + 2*sin(x2 - 0.5)'
    },
    'model_tag': model_tag,
    'plot3d_path': plot3d_path,
    'train_plot_path': train_plot_path,
}, final_model_path)
print(f"Final model saved to '{final_model_path}'")

# Also save just the model weights for easy loading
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

