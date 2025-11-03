#!/usr/bin/env python3
"""
Refactored SNN training script for sin(x1) + 2*sin(x2 - 0.5) regression.
Uses generic utilities for comparison, visualization, and evaluation.

Architecture: [2 x 8 x 1] with first-to-fire encoding
Author: Refactored for extensibility
Date: Oct 17, 2025
"""

import sys
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import os
import re
from glob import glob
from pathlib import Path

# Add src to path
sys.path.append('src')
from snn_utils import (calculate_accuracy, create_test_input)

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FirstToFireSNN(nn.Module):
    """SNN model with first-to-fire encoding for 2-input regression."""
    
    def __init__(self, num_inputs, num_hidden, num_outputs, beta, num_steps):
        super().__init__()
        
        self.num_steps = num_steps
        
        # Hidden layer
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(), 
                             threshold=1.0)
        
        # Output layer
        self.fc_out = nn.Linear(num_hidden, num_outputs)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(),
                                threshold=1.0)
        
        # Learnable output scaling
        self.output_scale = nn.Parameter(torch.tensor([1.0]))
        self.output_bias = nn.Parameter(torch.tensor([0.0]))
    
    def forward(self, x, time_steps=None, record_patterns=False):
        """
        Forward pass with first-to-fire encoding.
        
        Args:
            x: Input tensor
            time_steps: Number of time steps (uses self.num_steps if None)
            record_patterns: Whether to record spike patterns
            
        Returns:
            If record_patterns: dict with spike patterns
            Else: (output, first_spike_times) tuple
        """
        time_steps = time_steps or self.num_steps
        
        # Normalize input
        x_norm = x / (2 * np.pi)
        
        # Initialize hidden states
        mem1 = self.lif1.init_leaky()
        mem_out = self.lif_out.init_leaky()
        
        # Recording containers
        spk1_rec = []
        spk_out_rec = []
        
        # Track first spike times
        first_spike_time = torch.full((x.size(0), self.fc_out.out_features),
                                     time_steps + 1.0, dtype=torch.float32,
                                     device=x.device)
        has_spiked = torch.zeros((x.size(0), self.fc_out.out_features),
                                dtype=torch.bool, device=x.device)
        
        # Simulate over time steps
        for step in range(time_steps):
            cur1 = self.fc1(x_norm)
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur_out = self.fc_out(spk1)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)
            
            if record_patterns:
                spk1_rec.append(spk1)
                spk_out_rec.append(spk_out)
            
            # Record first spike time
            new_spike_mask = spk_out.bool() & ~has_spiked
            first_spike_time = torch.where(
                new_spike_mask,
                torch.full_like(first_spike_time, float(step + 1)),
                first_spike_time
            )
            has_spiked = has_spiked | spk_out.bool()
        
        if record_patterns:
            return {
                'spikes1': torch.stack(spk1_rec, dim=0),
                'spikes2': torch.stack(spk_out_rec, dim=0),
            }
        
        # Compute output from spike timing
        normalized_time = first_spike_time / (time_steps + 1)
        time_based_output = 1.0 - normalized_time
        
        # Combine with spike count
        spike_count = has_spiked.float()
        raw_output = time_based_output * 0.7 + spike_count * 0.3
        
        # Apply learnable scaling
        output = raw_output * self.output_scale + self.output_bias
        
        return output, first_spike_time


class SNNTrainer:
    """Generic trainer for SNN models."""
    
    def __init__(self, model, config, train_loader, test_data,
                 model_tag, save_dir='trained_models'):
        """
        Args:
            model: SNN model to train
            config: ModelConfig instance
            train_loader: Training data loader
            test_data: Tuple of (x_test, y_test) tensors
            model_tag: Tag for saving models
            save_dir: Directory to save models
        """
        self.model = model.to(config.device)
        self.config = config
        self.train_loader = train_loader
        self.x_test, self.y_test = test_data
        self.model_tag = model_tag
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Training state
        self.train_losses = []
        self.test_losses = []
        self.train_accuracies = []
        self.test_accuracies = []
        self.start_epoch = 0
        
        # Optimizer and scheduler
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.01, 
                                         weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
    
    def save_checkpoint(self, epoch, checkpoint_type='epoch'):
        """Save model checkpoint."""
        if checkpoint_type == 'final':
            path = self.save_dir / f"snn_{self.model_tag}_final.pth"
        else:
            path = self.save_dir / f"snn_{self.model_tag}_epoch_{epoch}.pth"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'config': self.config,
        }, path)
        
        return path
    
    def load_checkpoint(self, path=None):
        """Load model checkpoint."""
        if path is None:
            # Try to load final model
            path = self.save_dir / f"snn_{self.model_tag}_final.pth"
        
        if not Path(path).exists():
            return False
        
        checkpoint = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint.get('epoch', 0)
        self.train_losses = checkpoint.get('train_losses', [])
        self.test_losses = checkpoint.get('test_losses', [])
        self.train_accuracies = checkpoint.get('train_accuracies', [])
        self.test_accuracies = checkpoint.get('test_accuracies', [])
        
        return True
    
    def train_epoch(self, accum_steps=4):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0
        
        for bidx, (batch_x, batch_y) in enumerate(self.train_loader):
            output, _ = self.model(batch_x)
            loss = self.criterion(output, batch_y)
            
            (loss / accum_steps).backward()
            
            if (bidx + 1) % accum_steps == 0 or (bidx + 1) == len(self.train_loader):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            
            epoch_loss += loss.item()
        
        return epoch_loss / len(self.train_loader)
    
    def evaluate(self, data_x, data_y, subset_size=None):
        """Evaluate model on given data."""
        self.model.eval()
        
        if subset_size:
            data_x = data_x[:subset_size]
            data_y = data_y[:subset_size]
        
        with torch.no_grad():
            output, _ = self.model(data_x)
            loss = self.criterion(output, data_y).item()
            accuracy = calculate_accuracy(output, data_y)
        
        return loss, accuracy
    
    def train(self, num_epochs, early_stopping_patience=30, 
             checkpoint_interval=10, resume=True):
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            checkpoint_interval: Save checkpoint every N epochs
            resume: Whether to resume from checkpoint
        """
        # Try to resume
        if resume and self.load_checkpoint():
            print(f"\n{'='*50}")
            print("Loaded existing checkpoint!")
            print(f"Epoch: {self.start_epoch}")
            print(f"Train Accuracy: {self.train_accuracies[-1]:.2f}%")
            print(f"Test Accuracy: {self.test_accuracies[-1]:.2f}%")
            print(f"{'='*50}\n")
        
        best_val = float('inf')
        patience_count = 0
        
        epoch_pbar = tqdm(range(self.start_epoch, num_epochs),
                         desc="Training Progress", unit="epoch")
        
        for epoch in epoch_pbar:
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Evaluate
            train_loss_eval, train_acc = self.evaluate(
                self.train_loader.dataset.tensors[0][:1000],
                self.train_loader.dataset.tensors[1][:1000]
            )
            test_loss, test_acc = self.evaluate(self.x_test, self.y_test)
            
            self.train_accuracies.append(train_acc)
            self.test_losses.append(test_loss)
            self.test_accuracies.append(test_acc)
            
            # Learning rate scheduling
            self.scheduler.step(test_loss)
            
            # Early stopping
            if test_loss + 1e-4 < best_val:
                best_val = test_loss
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= early_stopping_patience:
                    tqdm.write(f"Early stopping at epoch {epoch+1}")
                    break
            
            # Update progress bar
            scale = self.model.output_scale.item()
            bias = self.model.output_bias.item()
            epoch_pbar.set_postfix({
                'train_loss': f'{train_loss:.4f}',
                'test_loss': f'{test_loss:.4f}',
                'train_acc': f'{train_acc:.1f}%',
                'test_acc': f'{test_acc:.1f}%',
                'scale': f'{scale:.3f}',
                'bias': f'{bias:.3f}'
            })
            
            # Save checkpoint
            if (epoch + 1) % checkpoint_interval == 0:
                path = self.save_checkpoint(epoch + 1, 'epoch')
                tqdm.write(f"Checkpoint saved: {path}")
        
        # Save final model
        final_path = self.save_checkpoint(epoch + 1, 'final')
        print(f"\nFinal model saved: {final_path}")
        
        return self.train_losses, self.test_losses, self.train_accuracies, self.test_accuracies


def generate_sin_data(n_samples, x_range=(-2*np.pi, 2*np.pi), add_noise=False):
    """
    Generate data for f(x1, x2) = sin(x1) + 2*sin(x2 - 0.5).
    
    Args:
        n_samples: Number of samples
        x_range: Range for x1 and x2
        add_noise: Whether to add Gaussian noise
        
    Returns:
        (x, y) tuple of numpy arrays
    """
    x1 = np.random.uniform(x_range[0], x_range[1], n_samples)
    x2 = np.random.uniform(x_range[0], x_range[1], n_samples)
    x = np.column_stack([x1, x2])
    
    y = np.sin(x1) + 2 * np.sin(x2 - 0.5)
    if add_noise:
        y += 0.01 * np.random.randn(n_samples)
    
    return x, y.reshape(-1, 1)


def sin_function(x1, x2):
    """Target function: sin(x1) + 2*sin(x2 - 0.5)."""
    return np.sin(x1) + 2 * np.sin(x2 - 0.5)


def main():
    """Main training and evaluation function."""
    print("="*80)
    print("SNN TRAINING: sin(x1) + 2*sin(x2 - 0.5) - REFACTORED")
    print("="*80)
    
    # Configuration
    num_inputs = 2
    num_hidden = 8
    num_outputs = 1
    num_steps = 4
    beta = 0.95
    
    config = ModelConfig(
        input_size=num_inputs,
        hidden_sizes=[num_hidden],
        output_size=num_outputs,
        num_steps=num_steps,
        beta=beta,
        threshold=1.0,
        encoding_scheme="first-to-fire",
        device=str(device)
    )
    
    print(f"\nDevice: {device}")
    print(f"Architecture: [{num_inputs} x {num_hidden} x {num_outputs}]")
    print(f"Time steps: {num_steps}, Beta: {beta}")
    
    # Generate data
    print("\nGenerating data...")
    x_train, y_train = generate_sin_data(10000, add_noise=True)
    x_test, y_test = generate_sin_data(2000, add_noise=False)
    
    x_train_tensor = torch.FloatTensor(x_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    x_test_tensor = torch.FloatTensor(x_test).to(device)
    y_test_tensor = torch.FloatTensor(y_test).to(device)
    
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Create model
    model = FirstToFireSNN(num_inputs, num_hidden, num_outputs, beta, num_steps)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Create trainer
    model_tag = f"arch-{num_inputs}x{num_hidden}x{num_outputs}_T{num_steps}_beta{beta:.2f}"
    trainer = SNNTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        test_data=(x_test_tensor, y_test_tensor),
        model_tag=model_tag
    )
    
    # Train
    print("\nStarting training...")
    train_losses, test_losses, train_accs, test_accs = trainer.train(
        num_epochs=200,
        early_stopping_patience=30,
        checkpoint_interval=10,
        resume=True
    )
    
    # Final evaluation
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"Train Loss: {train_losses[-1]:.4f}")
    print(f"Test Loss:  {test_losses[-1]:.4f}")
    print(f"Train Acc:  {train_accs[-1]:.2f}%")
    print(f"Test Acc:   {test_accs[-1]:.2f}%")
    
    # Visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    Path("plots").mkdir(exist_ok=True)
    
    # Training metrics
    SNNVisualization.plot_training_metrics(
        train_losses, test_losses, train_accs, test_accs,
        save_path=f"plots/training_metrics_{model_tag}.png"
    )
    
    # Get predictions for visualization
    model.eval()
    with torch.no_grad():
        y_pred, spike_times = model(x_test_tensor)
    
    y_test_np = y_test_tensor.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()
    error = y_pred_np - y_test_np
    spike_times_np = spike_times.cpu().numpy()
    
    # Regression results
    SNNVisualization.plot_regression_results(
        y_test_np, y_pred_np, error, spike_times_np,
        save_path=f"plots/regression_results_{model_tag}.png"
    )
    
    # 3D surface comparison
    SNNVisualization.plot_3d_surface_comparison(
        x_test, y_test, y_pred_np,
        target_function=sin_function,
        x_range=(-2*np.pi, 2*np.pi),
        save_path=f"plots/3d_surface_{model_tag}.png",
        title=f"3D Surface Comparison: y = sin(x1) + 2*sin(x2 - 0.5)"
    )
    
    # Decomposition comparison
    print("\n" + "="*80)
    print("DECOMPOSITION COMPARISON")
    print("="*80)
    
    test_sample = create_test_input(num_inputs, normalize=False)
    test_sample = test_sample * 2 * np.pi - np.pi  # Scale to [-π, π]
    
    comparator = SNNComparator(model, config)
    results = comparator.compare(test_sample, verbose=True)
    
    SNNVisualization.plot_spike_comparison(
        snntorch_result=results['snntorch']['result'],
        decomposed_layers=results['decomposed']['decomposed_layers'],
        save_path=f"plots/decomposition_comparison_{model_tag}.png",
        title=f"Decomposition Comparison (Beta={beta})"
    )
    
    print("\n" + "="*80)
    print("ALL COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
