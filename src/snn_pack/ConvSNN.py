from .utils import *
import snntorch as snn
from typing import Callable
from snntorch import utils as snn_utils


class ConvSNN(nn.Module):
    def __init__(
        self,
        input_size: tuple,  # (channels, height, width)
        conv_channels: list,  # [8, 16] for conv layer output channels
        kernel_sizes: list,  # [5, 5] for conv kernel sizes
        beta: float | list,  # LIF decay constant(s)
        spike_grad: Callable | list,  # Spike gradient function(s)
        num_classes: int = 10,
        dropout_p: float = 0.3,
        pool_kernel: int = 2,
        threshold: float = 1.0,  # Spike threshold
    ):
        """
        Initialize the ConvSNN model.
        Args:
            input_size: Input image size (channels, height, width)
            conv_channels: List of output channels for each conv layer
            kernel_sizes: List of kernel sizes for each conv layer
            beta: LIF membrane decay constant(s) β∈[0,1]
            spike_grad: Spike gradient function(s)
            num_classes: Number of output classes; Default: 10
            dropout_p: Dropout probability; Default: 0.3
            pool_kernel: Pooling kernel size; Default: 2
            threshold: Spike threshold; Default: 1.0
        Returns:
            None
        """
        super().__init__()

        # Ensure conv_channels and kernel_sizes are lists
        if not isinstance(conv_channels, list):
            conv_channels = [conv_channels]
        if not isinstance(kernel_sizes, list):
            kernel_sizes = [kernel_sizes] * len(conv_channels)
        elif len(kernel_sizes) == 1:
            kernel_sizes = kernel_sizes * len(conv_channels)

        # Handle LIF configs - convert to lists if single values provided
        if not isinstance(beta, list):
            beta = [beta] * (len(conv_channels) + 1)  # +1 for output LIF
        if not isinstance(spike_grad, list):
            spike_grad = [spike_grad] * (len(conv_channels) + 1)

        self.threshold = threshold
        self.conv_layers = nn.ModuleList()
        self.relu_layers = nn.ModuleList()
        self.lif_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()

        # Build convolutional layers dynamically
        in_channels = input_size[0]
        for i, (out_channels, kernel_size) in enumerate(
            zip(conv_channels, kernel_sizes)
        ):
            # Convolutional layer
            self.conv_layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=0,
                )
            )
            # ReLU activation
            self.relu_layers.append(nn.ReLU())
            # LIF layer
            self.lif_layers.append(
                self._define_lif(beta[i], spike_grad[i], self.threshold, init_hidden=True, output=True)
            )
            # Pooling layer
            self.pool_layers.append(
                nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel)
            )

            in_channels = out_channels

        # Output layers
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(conv_channels[-1], num_classes)
        self.lif_output = self._define_lif(
            beta[-1], spike_grad[-1], self.threshold, init_hidden=True, output=True
        )
        
        # Voltage tracing attributes
        self.num_classes = num_classes
        self._voltage_tracing_enabled = False
        self._voltage = []  # List of tensors, one per time step
        self._spike_history = []    # List of tensors, one per time step
        self._current_time_step = 0

    def _define_lif(
        self,
        beta: float,  # LIF membrane decay constant β∈[0,1]
        spike_grad: Callable,  # Spike gradient
        threshold: float,  # Spike threshold
        init_hidden: bool = True,  # Initialize hidden state
        output: bool = True,  # Output layer
    ) -> snn.Leaky:
        """
        Define the LIF layer for the SNN.
        Args:
            beta: LIF membrane decay constant β∈[0,1]
            spike_grad: Spike gradient
            threshold: Spike threshold
            init_hidden: Initialize hidden state; Default: True
            output: Output layer; Default: True
        Returns:
            LIF: LIF layer
        """

        LIF = snn.Leaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad,
            init_hidden=init_hidden,
            output=output,
        )
        return LIF

    def forward(self, x: torch.Tensor, return_membrane: bool = False, return_both: bool = False) -> torch.Tensor:
        """
        Forward pass for one time step. Returns spikes or membrane potentials.
        Args:
            x: Input tensor [B, C, H, W]
            return_membrane: If True, return membrane potentials instead of spikes
        """
        # Process through convolutional layers
        for i in range(len(self.conv_layers)):
            x = self.conv_layers[i](x)
            x = self.relu_layers[i](x)
            spk = self.lif_layers[i](x)[0]  # Extract spike output
            x = self.pool_layers[i](spk)

        # Global average pooling and fully connected layers
        x = self.gap(x)  # shape [B, channels, 1, 1]
        x = x.view(x.size(0), -1)  # flatten to [B, channels]
        x = self.dropout(x)

        fc_output = self.fc(x)
        lif_result = self.lif_output(fc_output)
        
        # Store voltage data if tracing is enabled
        if self._voltage_tracing_enabled:
            self._store_voltage_data(lif_result[0], lif_result[1])
        
        if return_both:
            return lif_result[0], lif_result[1]  # Return (spikes, membrane_potentials)
        elif return_membrane:
            return lif_result[1]  # Extract membrane potential
        else:
            return lif_result[0]  # Extract spike output

    def backward(self, x: torch.Tensor) -> torch.Tensor:                # TODO: ask about this. if not implemented, how we got acc
        pass

    def train_step(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        num_steps: int,
        device: torch.device,
    ) -> tuple[float, float]:
        """
        Perform one training step (one batch) with SNN-specific multi-timestep processing.

        Args:
            images: Input images tensor [B, C, H, W]
            labels: Ground truth labels tensor [B]
            criterion: Loss function
            optimizer: Optimizer
            num_steps: Number of time steps for SNN simulation
            device: Device to run on

        Returns:
            (loss_value, accuracy_percent)
        """
        self.train()
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Reset all LIF layer hidden states
        snn_utils.reset(self)

        # Accumulate spikes over time steps
        # Use fixed number of classes instead of labels.max() to avoid dimension issues
        spike_sum = torch.zeros(images.size(0), 10, device=device)  # MNIST has 10 classes
        for _ in range(num_steps):
            spk = self(images)  # Forward pass
            spike_sum += spk

        logits = spike_sum / num_steps  # Average spike rate as logits

        # Calculate loss and backpropagate
                                    # TODO: CHECK IF CORRECT -- implement with surrogate later
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Calculate accuracy
        _, preds = logits.max(1)
        correct = preds.eq(labels).sum().item()
        accuracy = 100.0 * correct / labels.size(0)

        return loss.item(), accuracy

    def _store_voltage_data(self, spikes: torch.Tensor, membrane: torch.Tensor) -> None:
        """
        Store voltage and spike data for the current time step.
        
        Args:
            spikes: Spike tensor from output layer [batch_size, num_classes]
            membrane: Membrane potential tensor [batch_size, num_classes]
        """
        if self._voltage_tracing_enabled:
            # Store detached copies to avoid computational graph issues
            self._voltage.append(membrane.detach().clone())
            self._spike_history.append(spikes.detach().clone())
            self._current_time_step += 1
    
    def get_voltage_traces(self) -> dict:
        """
        Get the stored voltage traces.
        
        Returns:
            dict: Contains voltage and spike traces with metadata
                - 'voltage_traces': Tensor of shape [time_steps, batch_size, num_classes]
                - 'spike_traces': Tensor of shape [time_steps, batch_size, num_classes]
                - 'num_time_steps': Number of recorded time steps
                - 'batch_size': Batch size
                - 'num_classes': Number of output classes
        """
        if not self._voltage:
            return {
                'voltage_traces': torch.empty(0),
                'spike_traces': torch.empty(0),
                'num_time_steps': 0,
                'batch_size': 0,
                'num_classes': self.num_classes
            }
        
        # Stack the history into tensors
        voltage_traces = torch.stack(self._voltage, dim=0)  # [T, B, C]
        spike_traces = torch.stack(self._spike_history, dim=0)      # [T, B, C]
        
        return {
            'voltage_traces': voltage_traces,
            'spike_traces': spike_traces,
            'num_time_steps': len(self._voltage),
            'batch_size': voltage_traces.size(1) if len(self._voltage) > 0 else 0,
            'num_classes': self.num_classes
        }
    
                                                                # see if this is necessary or not

    def enable_voltage_tracing(self) -> None:
        """Enable voltage tracing to record membrane potentials and spikes."""
        self._voltage_tracing_enabled = True
        self.clear_voltage_traces()  # Clear any existing data
        print("Voltage tracing enabled")
    
    def disable_voltage_tracing(self) -> None:
        """Disable voltage tracing and clear stored data."""
        self._voltage_tracing_enabled = False
        self.clear_voltage_traces()
        print("Voltage tracing disabled")
    
    def clear_voltage_traces(self) -> None:
        """Clear all stored voltage and spike traces."""
        self._voltage.clear()
        self._spike_history.clear()
        self._current_time_step = 0
    
    # TODO: Implement test method
    def test(self, _x, _y):
        """Test method - to be implemented."""
        # TODO: Implement test functionality
        pass

    

    def visualize_single_neuron(self, neuron_idx: int, save_path: str = None) -> None:
        """
        Visualize voltage traces for a single neuron in the output layer.
        
        Args:
            neuron_idx: Index of the neuron to visualize (0 to num_classes-1)
            save_path: Optional path to save the plot
        """
        if not self._voltage:
            print("No voltage data available. Enable voltage tracing and run a forward pass first.")
            return
            
        if neuron_idx >= self.num_classes or neuron_idx < 0:
            print(f"Invalid neuron index {neuron_idx}. Must be between 0 and {self.num_classes-1}")
            return
        
        traces_data = self.get_voltage_traces()
        voltage_traces = traces_data['voltage_traces']  # [T, B, C]
        spike_traces = traces_data['spike_traces']
        
        # Extract data for the specific neuron across all time steps and samples
        neuron_voltages = voltage_traces[:, :, neuron_idx].cpu().numpy()  # [T, B]
        neuron_spikes = spike_traces[:, :, neuron_idx].cpu().numpy()      # [T, B]
        time_steps = np.arange(neuron_voltages.shape[0])
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # Plot voltage traces for each sample in the batch
        batch_size = neuron_voltages.shape[1]
        colors = plt.cm.viridis(np.linspace(0, 1, batch_size))
        
        for sample_idx in range(batch_size):
            sample_voltages = neuron_voltages[:, sample_idx]
            sample_spikes = neuron_spikes[:, sample_idx]
            
            # Plot voltage trace
            ax.plot(time_steps, sample_voltages, 
                   color=colors[sample_idx], linewidth=2, alpha=0.8,
                   label=f'Sample {sample_idx}')
            
            # Mark spike times
            spike_times = time_steps[sample_spikes > 0]
            spike_voltages = sample_voltages[sample_spikes > 0]
            if len(spike_times) > 0:
                ax.scatter(spike_times, spike_voltages, 
                          color='red', s=60, marker='^', alpha=0.9, 
                          edgecolors='black', linewidth=0.5, zorder=5)
        
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Membrane Potential (V)', fontsize=12)
        ax.set_title(f'Voltage Traces for Output Neuron {neuron_idx}', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add some statistics as text
        mean_voltage = np.mean(neuron_voltages)
        total_spikes = np.sum(neuron_spikes)
        ax.text(0.02, 0.98, f'Mean Voltage: {mean_voltage:.4f}V\nTotal Spikes: {int(total_spikes)}',
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Neuron {neuron_idx} visualization saved to {save_path}")
        
        plt.show()

    def visualize_all_neurons_heatmap(self, sample_idx: int = 0, save_path: str = None) -> None:
        """
        Visualize voltage traces for all neurons as a heatmap for a specific sample.
        
        Args:
            sample_idx: Which sample from the batch to visualize
            save_path: Optional path to save the plot
        """
        if not self._voltage:
            print("No voltage data available. Enable voltage tracing and run a forward pass first.")
            return
            
        traces_data = self.get_voltage_traces()
        voltage_traces = traces_data['voltage_traces']  # [T, B, C]
        spike_traces = traces_data['spike_traces']
        
        if sample_idx >= voltage_traces.size(1):
            print(f"Invalid sample index {sample_idx}. Batch size is {voltage_traces.size(1)}")
            return
        
        # Extract data for the specific sample
        sample_voltages = voltage_traces[:, sample_idx, :].cpu().numpy()  # [T, C]
        sample_spikes = spike_traces[:, sample_idx, :].cpu().numpy()      # [T, C]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Heatmap of voltages
        im1 = ax1.imshow(sample_voltages.T, aspect='auto', cmap='viridis', 
                        interpolation='nearest', origin='lower')
        ax1.set_ylabel('Neuron Index', fontsize=12)
        ax1.set_title(f'Voltage Heatmap - Sample {sample_idx}', fontsize=14, fontweight='bold')
        
        # Add colorbar for voltages
        cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
        cbar1.set_label('Membrane Potential (V)', fontsize=11)
        
        # Mark spike locations
        spike_neurons, spike_times = np.where(sample_spikes.T > 0)
        if len(spike_times) > 0:
            ax1.scatter(spike_times, spike_neurons, color='red', s=20, marker='*', alpha=0.8)
        
        # Heatmap of spikes
        im2 = ax2.imshow(sample_spikes.T, aspect='auto', cmap='Reds', 
                        interpolation='nearest', origin='lower')
        ax2.set_xlabel('Time Step', fontsize=12)
        ax2.set_ylabel('Neuron Index', fontsize=12)
        ax2.set_title('Spike Pattern', fontsize=14, fontweight='bold')
        
        # Add colorbar for spikes
        cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
        cbar2.set_label('Spike Activity', fontsize=11)
        
        plt.tight_layout()
        
        # save to file
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"All neurons heatmap saved to {save_path}")
        
        plt.show()

    def visualize(self, neuron_idx: int = None, mode: str = "single") -> None:
        """
        Main visualization method - wrapper for different visualization modes.
        
        Args:
            neuron_idx: Index of neuron to visualize (required for 'single' mode)
            mode: Visualization mode ('single', 'heatmap', 'stats')
        """
        if mode == "single":
            if neuron_idx is None:
                print("neuron_idx is required for 'single' mode")
                return
            self.visualize_single_neuron(neuron_idx)
        elif mode == "heatmap":
            self.visualize_all_neurons_heatmap()
        
        else:
            print(f"Unknown mode '{mode}'. Available modes: 'single', 'heatmap', 'stats'")
