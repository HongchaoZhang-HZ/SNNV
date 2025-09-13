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
                self._define_lif(beta[i], spike_grad[i], init_hidden=True, output=True)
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
            beta[-1], spike_grad[-1], init_hidden=True, output=True
        )

    def _define_lif(
        self,
        beta: float,  # LIF membrane decay constant β∈[0,1]
        spike_grad: Callable,  # Spike gradient
        init_hidden: bool = True,  # Initialize hidden state
        output: bool = True,  # Output layer
    ) -> snn.Leaky:
        """
        Define the LIF layer for the SNN.
        Args:
            beta: LIF membrane decay constant β∈[0,1]
            spike_grad: Spike gradient
            init_hidden: Initialize hidden state; Default: True
            output: Output layer; Default: True
            spike_grad: Spike gradient
        Returns:
            LIF: LIF layer
        """

        LIF = snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            init_hidden=init_hidden,
            output=output,
        )
        return LIF

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for one time step. Returns spikes.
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

        membrane = self.fc(x)
        spk_output = self.lif_output(membrane)[0]  # Extract spike output
        return spk_output

    def backward(self, x: torch.Tensor) -> torch.Tensor:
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
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Calculate accuracy
        _, preds = logits.max(1)
        correct = preds.eq(labels).sum().item()
        accuracy = 100.0 * correct / labels.size(0)

        return loss.item(), accuracy

    def test(self, _x, _y):
        """Test method - to be implemented."""
        # TODO: Implement test functionality
        pass

    def visualize(self, _x):
        """Visualization method - to be implemented."""
        # TODO: Implement visualization functionality
        pass
