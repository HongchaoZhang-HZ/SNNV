#!/usr/bin/env python3
"""
Generic utilities for SNN training, evaluation, and comparison.
Provides reusable classes for:
- SNN model comparison (SNNTorch vs Decomposed)
- Training visualization
- Statistical analysis
- First-to-fire encoding utilities

Author: Refactored for extensibility
Date: Oct 17, 2025
"""

import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import warnings

# Add src to path for imports
sys.path.append('src')
from snn_decomp import SNNContainer, DecompositionEngine


@dataclass
class ModelConfig:
    """Configuration for SNN model architecture and training."""
    input_size: int
    hidden_sizes: List[int]
    output_size: int
    num_steps: int
    beta: float
    threshold: float = 1.0
    encoding_scheme: str = "first-to-fire"
    device: str = "cpu"
    
    def __post_init__(self):
        """Validate configuration."""
        if self.beta <= 0 or self.beta >= 1:
            warnings.warn(f"Beta {self.beta} outside typical range (0, 1)")
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")


class SNNStatistics:
    """Calculate and store statistics for SNN spike patterns."""
    
    def __init__(self, spikes: torch.Tensor, layer_name: str = ""):
        """
        Args:
            spikes: Spike tensor of shape [T, batch, N] or [T, N]
            layer_name: Name of the layer for identification
        """
        self.spikes = spikes.squeeze().cpu().numpy()
        self.layer_name = layer_name
        self._compute_stats()
    
    def _compute_stats(self):
        """Compute statistics from spike patterns."""
        # Total spikes
        self.total_spikes = self.spikes.sum()
        
        # First spike times for each neuron
        self.first_spike_times = []
        num_neurons = self.spikes.shape[1] if self.spikes.ndim > 1 else 1
        
        if self.spikes.ndim == 1:
            spike_times = np.where(self.spikes > 0)[0]
            self.first_spike_times.append(spike_times[0] if len(spike_times) > 0 else -1)
        else:
            for neuron_idx in range(num_neurons):
                spike_times = np.where(self.spikes[:, neuron_idx] > 0)[0]
                if len(spike_times) > 0:
                    self.first_spike_times.append(spike_times[0])
                else:
                    self.first_spike_times.append(-1)
        
        # Active neurons (neurons that fired at least once)
        self.active_neurons = sum(1 for t in self.first_spike_times if t >= 0)
        self.total_neurons = len(self.first_spike_times)
        
        # Spikes per neuron
        if self.spikes.ndim > 1:
            self.spikes_per_neuron = self.spikes.sum(axis=0)
        else:
            self.spikes_per_neuron = np.array([self.spikes.sum()])
        
        # First-to-fire violations (neurons that spike more than once)
        self.ftf_violations = np.sum(self.spikes_per_neuron > 1)
    
    def summary(self) -> str:
        """Generate a summary string."""
        active_times = [t for t in self.first_spike_times if t >= 0]
        summary = f"{self.layer_name}:\n"
        summary += f"  Total spikes: {self.total_spikes:.0f}\n"
        summary += f"  Active neurons: {self.active_neurons}/{self.total_neurons}\n"
        if active_times:
            summary += f"  First spike times: {active_times}\n"
            summary += f"  Mean first spike: {np.mean(active_times):.2f}\n"
        summary += f"  FTF violations: {self.ftf_violations}\n"
        return summary
    
    def compare(self, other: 'SNNStatistics') -> Dict:
        """Compare with another SNNStatistics instance."""
        spike_diff = abs(self.total_spikes - other.total_spikes)
        active_diff = abs(self.active_neurons - other.active_neurons)
        
        # Match first spike times
        matching_first_spikes = sum(
            1 for t1, t2 in zip(self.first_spike_times, other.first_spike_times)
            if t1 == t2 and t1 >= 0
        )
        
        return {
            'spike_difference': spike_diff,
            'active_neuron_difference': active_diff,
            'matching_first_spikes': matching_first_spikes,
            'ftf_violation_difference': abs(self.ftf_violations - other.ftf_violations)
        }


class SNNComparator:
    """Compare SNNTorch model with decomposed implementation."""
    
    def __init__(self, model: nn.Module, config: ModelConfig):
        """
        Args:
            model: SNNTorch model to compare
            config: Model configuration
        """
        self.model = model
        self.config = config
        self.model.eval()
    
    def run_snntorch(self, input_data: torch.Tensor, 
                     record_patterns: bool = True) -> Dict:
        """
        Run SNNTorch model and collect spike patterns.
        
        Args:
            input_data: Input tensor
            record_patterns: Whether to record detailed patterns
            
        Returns:
            Dictionary with spike patterns and statistics
        """
        with torch.no_grad():
            result = self.model(input_data, time_steps=self.config.num_steps, 
                               record_patterns=record_patterns)
        
        if not record_patterns or result is None:
            return {}
        
        # Extract spike patterns and compute statistics
        stats = {}
        for key, spikes in result.items():
            if 'spikes' in key:
                layer_name = key.replace('spikes', 'Layer ')
                stats[key] = SNNStatistics(spikes, layer_name)
        
        return {'result': result, 'stats': stats}
    
    def run_decomposed(self, input_data: torch.Tensor) -> Dict:
        """
        Run decomposed model using DecompositionEngine.
        
        Args:
            input_data: Input tensor
            
        Returns:
            Dictionary with decomposed layers and statistics
        """
        # Create container
        container = SNNContainer(
            model=self.model,
            encoding_scheme=self.config.encoding_scheme,
            time_steps=self.config.num_steps
        )
        
        # Create engine and decompose
        engine = DecompositionEngine(container)
        decomposed_layers = engine.decompose(input_data)
        
        # Extract statistics from LIF layers
        stats = {}
        for idx, layer in decomposed_layers.items():
            if layer.is_spiking and layer.spiking_pattern is not None:
                spikes = layer.spiking_pattern.to_dense()
                layer_name = f"Layer {idx} ({layer.layer_name})"
                stats[f'spikes{idx}'] = SNNStatistics(spikes, layer_name)
        
        return {'decomposed_layers': decomposed_layers, 'stats': stats}
    
    def compare(self, input_data: torch.Tensor, verbose: bool = True) -> Dict:
        """
        Run both models and compare results.
        
        Args:
            input_data: Input tensor
            verbose: Whether to print comparison results
            
        Returns:
            Dictionary with comparison results
        """
        # Run both models
        snntorch_result = self.run_snntorch(input_data, record_patterns=True)
        decomposed_result = self.run_decomposed(input_data)
        
        # Compare statistics
        comparisons = {}
        snntorch_stats = snntorch_result.get('stats', {})
        decomposed_stats = decomposed_result.get('stats', {})
        
        # Match corresponding layers
        for snn_key in snntorch_stats:
            for dec_key in decomposed_stats:
                if 'spikes1' in snn_key and 'spikes1' in dec_key:
                    comparisons['layer1'] = snntorch_stats[snn_key].compare(
                        decomposed_stats[dec_key])
                elif 'spikes2' in snn_key and 'spikes3' in dec_key:
                    comparisons['layer2'] = snntorch_stats[snn_key].compare(
                        decomposed_stats[dec_key])
        
        if verbose:
            self._print_comparison(snntorch_stats, decomposed_stats, comparisons)
        
        return {
            'snntorch': snntorch_result,
            'decomposed': decomposed_result,
            'comparisons': comparisons
        }
    
    def _print_comparison(self, snntorch_stats: Dict, decomposed_stats: Dict, 
                         comparisons: Dict):
        """Print formatted comparison results."""
        print("\n" + "="*80)
        print("SNNTORCH MODEL RESULTS")
        print("="*80)
        for stats in snntorch_stats.values():
            print(stats.summary())
        
        print("\n" + "="*80)
        print("DECOMPOSED MODEL RESULTS")
        print("="*80)
        for stats in decomposed_stats.values():
            print(stats.summary())
        
        print("\n" + "="*80)
        print("COMPARISON METRICS")
        print("="*80)
        for layer_name, comp in comparisons.items():
            print(f"{layer_name}:")
            for metric, value in comp.items():
                print(f"  {metric}: {value}")


class SNNVisualization:
    """Visualization utilities for SNN training and comparison."""
    
    @staticmethod
    def plot_spike_comparison(snntorch_result: Dict, decomposed_layers: Dict,
                            save_path: Optional[str] = None,
                            title: str = "Spike Pattern Comparison"):
        """
        Create comprehensive spike pattern comparison plots.
        
        Args:
            snntorch_result: Results from SNNTorch model
            decomposed_layers: Results from decomposed model
            save_path: Path to save the figure
            title: Figure title
        """
        # Extract spike patterns from SNNTorch result
        orig_patterns = []
        for key, val in snntorch_result.items():
            if 'spikes' in key and isinstance(val, torch.Tensor):
                orig_patterns.append(val.squeeze().detach().cpu().numpy())
        
        # Extract spike patterns from decomposed layers
        decomp_patterns = []
        for idx, layer in decomposed_layers.items():
            if layer.is_spiking and layer.spiking_pattern is not None:
                spikes = layer.spiking_pattern.to_dense().cpu().numpy()
                decomp_patterns.append(spikes)
        
        if not orig_patterns or not decomp_patterns:
            print("Warning: No spike patterns to plot")
            return
        
        # Create figure
        n_layers = min(len(orig_patterns), len(decomp_patterns))
        fig, axes = plt.subplots(n_layers, 4, figsize=(20, 5*n_layers))
        
        if n_layers == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Plot each layer
        for i in range(n_layers):
            SNNVisualization._plot_layer_comparison(
                axes[i], orig_patterns[i], decomp_patterns[i], f"Layer {i+1}"
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nComparison plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def _plot_layer_comparison(axes, orig_spikes, decomp_spikes, title):
        """Plot comparison for a single layer."""
        # Original spikes heatmap
        sns.heatmap(orig_spikes.T, ax=axes[0], cbar=True, cmap='Blues',
                   cbar_kws={'label': 'Spike'})
        axes[0].set_title(f'{title} - SNNTorch', fontweight='bold')
        axes[0].set_xlabel('Time Steps')
        axes[0].set_ylabel('Neurons')
        
        # Decomposed spikes heatmap
        sns.heatmap(decomp_spikes.T, ax=axes[1], cbar=True, cmap='Reds',
                   cbar_kws={'label': 'Spike'})
        axes[1].set_title(f'{title} - Decomposed', fontweight='bold')
        axes[1].set_xlabel('Time Steps')
        axes[1].set_ylabel('Neurons')
        
        # Difference heatmap
        diff = orig_spikes - decomp_spikes
        sns.heatmap(diff.T, ax=axes[2], cbar=True, cmap='RdBu_r', center=0,
                   cbar_kws={'label': 'Difference'})
        axes[2].set_title(f'{title} - Difference', fontweight='bold')
        axes[2].set_xlabel('Time Steps')
        axes[2].set_ylabel('Neurons')
        
        # Statistics
        stats_text = SNNVisualization._generate_comparison_stats(
            orig_spikes, decomp_spikes
        )
        
        axes[3].text(0.05, 0.95, stats_text, transform=axes[3].transAxes,
                    verticalalignment='top', fontfamily='monospace', fontsize=8)
        axes[3].set_title(f'{title} - Statistics', fontweight='bold')
        axes[3].axis('off')
    
    @staticmethod
    def _generate_comparison_stats(orig_spikes, decomp_spikes) -> str:
        """Generate statistics text for comparison plot."""
        diff = orig_spikes - decomp_spikes
        total_orig = orig_spikes.sum()
        total_decomp = decomp_spikes.sum()
        mse = np.mean(diff**2)
        max_diff = np.abs(diff).max()
        agreement = np.mean(orig_spikes == decomp_spikes)
        
        # First-spike analysis
        orig_first_spikes = []
        decomp_first_spikes = []
        matching_first_spikes = 0
        
        for neuron_idx in range(orig_spikes.shape[1]):
            orig_times = np.where(orig_spikes[:, neuron_idx] > 0)[0]
            decomp_times = np.where(decomp_spikes[:, neuron_idx] > 0)[0]
            
            orig_first = orig_times[0] if len(orig_times) > 0 else -1
            decomp_first = decomp_times[0] if len(decomp_times) > 0 else -1
            
            if orig_first >= 0:
                orig_first_spikes.append(orig_first)
            if decomp_first >= 0:
                decomp_first_spikes.append(decomp_first)
            
            if orig_first == decomp_first and orig_first >= 0:
                matching_first_spikes += 1
        
        # FTF violations
        orig_spikes_per_neuron = orig_spikes.sum(axis=0)
        decomp_spikes_per_neuron = decomp_spikes.sum(axis=0)
        orig_violations = np.sum(orig_spikes_per_neuron > 1)
        decomp_violations = np.sum(decomp_spikes_per_neuron > 1)
        
        stats_text = (
            f"Total Spikes:\n"
            f"  SNNTorch: {total_orig:.0f}\n"
            f"  Decomposed: {total_decomp:.0f}\n"
            f"  Difference: {total_orig - total_decomp:.0f}\n\n"
            f"Neurons Fired:\n"
            f"  SNNTorch: {len(orig_first_spikes)}\n"
            f"  Decomposed: {len(decomp_first_spikes)}\n"
            f"  Matching first spikes: {matching_first_spikes}\n\n"
            f"Error Metrics:\n"
            f"  MSE: {mse:.4f}\n"
            f"  Max |diff|: {max_diff:.2f}\n"
            f"  Agreement: {agreement:.2%}\n\n"
            f"First-to-Fire Validation:\n"
            f"  SNNTorch violations: {orig_violations}\n"
            f"  Decomposed violations: {decomp_violations}\n\n"
            f"First-Spike Timing:\n"
            f"  SNNTorch mean: {np.mean(orig_first_spikes) if orig_first_spikes else 0:.1f}\n"
            f"  Decomp mean: {np.mean(decomp_first_spikes) if decomp_first_spikes else 0:.1f}"
        )
        
        return stats_text
    
    @staticmethod
    def plot_training_metrics(train_losses: List[float], test_losses: List[float],
                             train_accuracies: List[float], test_accuracies: List[float],
                             save_path: Optional[str] = None):
        """
        Plot training metrics (loss and accuracy).
        
        Args:
            train_losses: Training loss history
            test_losses: Test loss history
            train_accuracies: Training accuracy history
            test_accuracies: Test accuracy history
            save_path: Path to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(train_losses, 'b-', label='Train Loss', alpha=0.7)
        ax1.plot(test_losses, 'r-', label='Test Loss', alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MSE Loss')
        ax1.set_yscale('log')
        ax1.set_title('Training & Test Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(train_accuracies, 'c-', label='Train Accuracy', alpha=0.7)
        ax2.plot(test_accuracies, 'm-', label='Test Accuracy', alpha=0.7)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_ylim([0, 100])
        ax2.set_title('Training & Test Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training metrics saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_3d_surface_comparison(x_test: np.ndarray, y_test: np.ndarray,
                                   y_pred: np.ndarray,
                                   target_function: Callable,
                                   x_range: Tuple[float, float],
                                   save_path: Optional[str] = None,
                                   title: str = "3D Surface Comparison"):
        """
        Plot 3D surface comparison for 2-input regression problems.
        
        Args:
            x_test: Test input data [N, 2]
            y_test: Test target values [N, 1]
            y_pred: Predicted values [N, 1]
            target_function: Function to compute ideal surface
            x_range: (min, max) range for x1 and x2
            save_path: Path to save the figure
            title: Figure title
        """
        # Create grid for surface
        n_grid = 50
        x1_grid = np.linspace(x_range[0], x_range[1], n_grid)
        x2_grid = np.linspace(x_range[0], x_range[1], n_grid)
        X1_mesh, X2_mesh = np.meshgrid(x1_grid, x2_grid)
        
        # Compute ideal surface
        Y_ideal = target_function(X1_mesh, X2_mesh)
        
        # Compute predicted surface
        x_grid_flat = np.column_stack([X1_mesh.flatten(), X2_mesh.flatten()])
        # Assuming y_pred needs to be recomputed on grid (passed as function)
        # For now, we'll interpolate from test data
        from scipy.interpolate import griddata
        Y_pred = griddata(x_test, y_pred.flatten(), 
                         (X1_mesh, X2_mesh), method='cubic')
        
        # Create figure
        fig = plt.figure(figsize=(18, 7))
        
        # Plot 1: Ideal surface
        ax1 = fig.add_subplot(131, projection='3d')
        surf1 = ax1.plot_surface(X1_mesh, X2_mesh, Y_ideal, cmap='viridis',
                                alpha=0.9, edgecolor='none', linewidth=0,
                                antialiased=True)
        ax1.set_xlabel('x1', fontsize=10)
        ax1.set_ylabel('x2', fontsize=10)
        ax1.set_zlabel('y', fontsize=10)
        ax1.set_title('Ideal Function', fontsize=12, fontweight='bold')
        ax1.view_init(elev=20, azim=45)
        fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
        
        # Plot 2: SNN prediction
        ax2 = fig.add_subplot(132, projection='3d')
        surf2 = ax2.plot_surface(X1_mesh, X2_mesh, Y_pred, cmap='plasma',
                                alpha=0.9, edgecolor='none', linewidth=0,
                                antialiased=True)
        ax2.set_xlabel('x1', fontsize=10)
        ax2.set_ylabel('x2', fontsize=10)
        ax2.set_zlabel('y', fontsize=10)
        ax2.set_title('SNN Output', fontsize=12, fontweight='bold')
        ax2.view_init(elev=20, azim=45)
        fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)
        
        # Plot 3: Error surface
        ax3 = fig.add_subplot(133, projection='3d')
        Y_error = Y_pred - Y_ideal
        surf3 = ax3.plot_surface(X1_mesh, X2_mesh, Y_error, cmap='coolwarm',
                                alpha=0.9, edgecolor='none', linewidth=0,
                                antialiased=True)
        ax3.set_xlabel('x1', fontsize=10)
        ax3.set_ylabel('x2', fontsize=10)
        ax3.set_zlabel('Error', fontsize=10)
        ax3.set_title('Prediction Error', fontsize=12, fontweight='bold')
        ax3.view_init(elev=20, azim=45)
        fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"3D surface comparison saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        # Print statistics
        mse = np.nanmean(Y_error**2)
        rmse = np.sqrt(mse)
        max_error = np.nanmax(np.abs(Y_error))
        print(f"\n3D Surface Error Metrics:")
        print(f"  MSE:        {mse:.4f}")
        print(f"  RMSE:       {rmse:.4f}")
        print(f"  Max Error:  {max_error:.4f}")
    
    @staticmethod
    def plot_regression_results(y_test: np.ndarray, y_pred: np.ndarray,
                               error: np.ndarray,
                               spike_times: Optional[np.ndarray] = None,
                               save_path: Optional[str] = None):
        """
        Plot regression results (scatter, error distribution, spike times).
        
        Args:
            y_test: Test target values
            y_pred: Predicted values
            error: Prediction errors
            spike_times: Optional spike time distribution
            save_path: Path to save the figure
        """
        n_plots = 3 if spike_times is not None else 2
        fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 5))
        
        if n_plots == 2:
            axes = list(axes)
        
        # Scatter plot
        axes[0].scatter(y_test, y_pred, alpha=0.3, s=5)
        axes[0].plot([y_test.min(), y_test.max()],
                    [y_test.min(), y_test.max()],
                    'r--', label='Perfect Prediction', linewidth=2)
        axes[0].set_xlabel('Ground Truth')
        axes[0].set_ylabel('SNN Prediction')
        axes[0].set_title('Predictions vs Ground Truth')
        axes[0].legend()
        axes[0].grid(True)
        
        # Error distribution
        axes[1].hist(error, bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[1].set_xlabel('Prediction Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'Error Distribution\n(Mean: {error.mean():.4f}, Std: {error.std():.4f})')
        axes[1].grid(True, alpha=0.3)
        
        # Spike time distribution
        if spike_times is not None:
            axes[2].hist(spike_times.flatten(), bins=20, alpha=0.7,
                        color='purple', edgecolor='black')
            axes[2].set_xlabel('First Spike Time (steps)')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('First-to-Fire Spike Times')
            axes[2].grid(True, alpha=0.3)
            axes[2].axvline(spike_times.mean(), color='r', linestyle='--',
                          label=f'Mean: {spike_times.mean():.2f}')
            axes[2].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Regression results saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor,
                      tolerance: float = 0.15) -> float:
    """
    Calculate percentage of predictions within tolerance of target values.
    
    Args:
        predictions: Predicted values
        targets: Target values
        tolerance: Fraction of target range (default 0.15 = 15%)
        
    Returns:
        Accuracy percentage
    """
    target_range = targets.max() - targets.min()
    abs_tolerance = tolerance * target_range
    correct = torch.abs(predictions - targets) <= abs_tolerance
    accuracy = (correct.float().mean() * 100).item()
    return accuracy


def create_test_input(input_size: int, seed: int = 42,
                     normalize: bool = True) -> torch.Tensor:
    """
    Create a test input for first-to-fire encoding.
    
    Args:
        input_size: Size of input vector
        seed: Random seed for reproducibility
        normalize: Whether to normalize to [0, 1]
        
    Returns:
        Test input tensor
    """
    torch.manual_seed(seed)
    x = torch.randn(input_size).abs()
    if normalize:
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x
