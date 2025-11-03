"""
NASA Li-ion Battery RUL Prediction with First-to-Fire SNN

This example demonstrates a spiking neural network for predicting Remaining Useful
Life (RUL) of NASA Li-ion batteries using first-to-fire (latency) encoding.

Dataset: NASA Battery Dataset (Kaggle)
- Battery aging data from various test conditions
- Features: voltage, current, temperature, capacity, etc.
- Target: Remaining Useful Life (RUL) or State of Health (SOH)

Network Architecture (Simple for Verification):
- Input: N features → First-to-fire encoding (25 timesteps)
- FC1: N → 16 neurons, LIF
- FC2: 16 → 8 neurons, LIF
- FC3: 8 → 1 output (regression, no LIF)
- Output: Single neuron → First-to-fire decoding → RUL value

Encoding Strategy:
- Input: Normalized features → first-to-fire encoding (higher value → earlier spike)
- Output: Spike time → RUL prediction (earlier spike → higher RUL)

Reference: Inspired by MNIST FTF Classifier
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import snntorch as snn
import torch
import torch.nn as nn
from snntorch import spikegen, surrogate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import kagglehub
from kagglehub import KaggleDatasetAdapter


class SNNBatteryRegressor(nn.Module):
    """
    Optimized SNN Regressor for battery RUL prediction with first-to-fire encoding.
    
    Architecture (Balanced for Accuracy + Verification):
        - FC1: input_dim → 32 neurons, BatchNorm, LIF
        - FC2: 32 → 16 neurons, BatchNorm, LIF
        - FC3: 16 → 1 output (regression, no LIF)
    """

    def __init__(self, input_dim, beta=0.95, num_steps=25):
        """
        Initialize SNN regressor.

        Args:
            input_dim: Number of input features
            beta: Decay rate for LIF neurons (0 < beta < 1)
            num_steps: Number of simulation time steps
        """
        super().__init__()

        self.input_dim = input_dim
        self.num_steps = num_steps
        self.beta = beta

        # Fully connected layers (optimized for accuracy while verification-friendly)
        self.fc1 = nn.Linear(input_dim, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(slope=50))
        
        self.fc2 = nn.Linear(32, 16)
        self.bn2 = nn.BatchNorm1d(16)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid(slope=50))
        
        self.fc3 = nn.Linear(16, 1)  # Regression output (no LIF)
        
        # Initialize weights with Kaiming initialization (better for ReLU-like activations)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights with Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass through the SNN.

        Args:
            x: Input tensor of shape (batch, input_dim, num_steps)

        Returns:
            out_rec: Output values of shape (num_steps, batch, 1)
        """
        batch_size = x.shape[0]

        # Initialize membrane potentials for LIF layers
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record outputs over time
        out_rec = []

        # Simulate over time steps
        for step in range(self.num_steps):
            # Input at current time step: (batch, input_dim)
            x_t = x[:, :, step]

            # FC1 + BatchNorm + LIF1
            cur1 = self.fc1(x_t)
            cur1 = self.bn1(cur1)
            spk1, mem1 = self.lif1(cur1, mem1)

            # FC2 + BatchNorm + LIF2
            cur2 = self.fc2(spk1)
            cur2 = self.bn2(cur2)
            spk2, mem2 = self.lif2(cur2, mem2)

            # FC3 (output, no LIF)
            out = self.fc3(spk2)

            out_rec.append(out)

        # Stack over time dimension: (num_steps, batch, 1)
        out_rec = torch.stack(out_rec, dim=0)

        return out_rec


def encode_first_to_fire(features, num_steps=25):
    """
    Encode battery features using first-to-fire (latency) encoding.
    
    Higher feature value → earlier spike time.

    Args:
        features: Feature tensor (batch, input_dim) with values in [0, 1]
        num_steps: Number of time steps

    Returns:
        Spike trains (batch, input_dim, num_steps)
    """
    # snntorch.spikegen.latency returns (time, batch, features)
    # It converts higher values to earlier spike times
    spikes = spikegen.latency(
        features,
        num_steps=num_steps,
        linear=True,  # Linear time encoding
        normalize=True,  # Normalize to use full time range
    )

    # Permute to (batch, features, time)
    spikes = spikes.permute(1, 2, 0).contiguous()

    return spikes


def decode_first_to_fire_regression(out_rec, num_steps, training=False):
    """
    Decode output using weighted average (later timesteps matter more).
    
    For regression tasks, we use exponentially weighted mean where later
    time steps have higher weight, as they contain more integrated information.

    Args:
        out_rec: Output values over time (num_steps, batch, 1)
        num_steps: Number of time steps
        training: If True, return differentiable output; else return predictions

    Returns:
        predictions (batch, 1) - RUL predictions
    """
    # Create exponential weights (later timesteps have higher weight)
    # Weight grows exponentially: w_t = exp(t / num_steps)
    time_indices = torch.arange(num_steps, dtype=torch.float32, device=out_rec.device)
    weights = torch.exp(time_indices / num_steps)  # (num_steps,)
    weights = weights / weights.sum()  # Normalize to sum to 1
    weights = weights.view(-1, 1, 1)  # (num_steps, 1, 1)
    
    # Weighted average over time
    predictions = torch.sum(out_rec * weights, dim=0)  # (batch, 1)
    
    return predictions


def engineer_battery_features(df):
    """
    Engineer physics-informed features for battery degradation.
    
    Args:
        df: DataFrame with raw battery measurements
        
    Returns:
        DataFrame with engineered features
    """
    df_eng = df.copy()
    
    # Capacity degradation features (if capacity exists)
    if 'capacity' in df.columns:
        # Capacity fade: deviation from initial capacity
        if 'battery_id' in df.columns:
            initial_capacity = df.groupby('battery_id')['capacity'].transform('first')
        else:
            initial_capacity = df['capacity'].iloc[0]
        df_eng['capacity_fade'] = initial_capacity - df['capacity']
        df_eng['capacity_fade_rate'] = df_eng.groupby('battery_id')['capacity'].diff() if 'battery_id' in df.columns else df['capacity'].diff()
        df_eng['capacity_fade_rate'] = df_eng['capacity_fade_rate'].fillna(0)
    
    # Power and energy features
    if 'voltage' in df.columns and 'current' in df.columns:
        df_eng['power'] = df['voltage'] * df['current']
        if 'battery_id' in df.columns:
            df_eng['energy_cumsum'] = df.groupby('battery_id')['power'].cumsum()
        else:
            df_eng['energy_cumsum'] = df['power'].cumsum()
    
    # Temperature deviation (batteries degrade faster at extreme temps)
    if 'temperature' in df.columns:
        if 'battery_id' in df.columns:
            mean_temp = df.groupby('battery_id')['temperature'].transform('mean')
        else:
            mean_temp = df['temperature'].mean()
        df_eng['temp_deviation'] = df['temperature'] - mean_temp
    
    # Voltage drop (indicator of degradation)
    if 'voltage' in df.columns:
        if 'battery_id' in df.columns:
            initial_voltage = df.groupby('battery_id')['voltage'].transform('first')
        else:
            initial_voltage = df['voltage'].iloc[0]
        df_eng['voltage_drop'] = initial_voltage - df['voltage']
    
    # Resistance increase (key degradation indicator)
    if 'resistance' in df.columns:
        if 'battery_id' in df.columns:
            initial_resistance = df.groupby('battery_id')['resistance'].transform('first')
        else:
            initial_resistance = df['resistance'].iloc[0]
        df_eng['resistance_increase'] = df['resistance'] - initial_resistance
    
    # Fill NaNs
    df_eng = df_eng.fillna(method='bfill').fillna(method='ffill').fillna(0)
    
    return df_eng


def temporal_train_test_split(df, val_split=0.15, test_split=0.15):
    """
    Split data temporally for time-series (train on early cycles, test on late cycles).
    This prevents data leakage and better reflects real-world deployment.
    
    Args:
        df: DataFrame with battery data
        val_split: Fraction for validation
        test_split: Fraction for test
        
    Returns:
        train_df, val_df, test_df
    """
    if 'battery_id' in df.columns and 'cycle' in df.columns:
        # Split each battery's lifecycle temporally
        train_dfs, val_dfs, test_dfs = [], [], []
        
        for battery_id in df['battery_id'].unique():
            battery_df = df[df['battery_id'] == battery_id].sort_values('cycle')
            n = len(battery_df)
            
            train_end = int(n * (1 - val_split - test_split))
            val_end = int(n * (1 - test_split))
            
            train_dfs.append(battery_df.iloc[:train_end])
            val_dfs.append(battery_df.iloc[train_end:val_end])
            test_dfs.append(battery_df.iloc[val_end:])
        
        train_df = pd.concat(train_dfs, ignore_index=True)
        val_df = pd.concat(val_dfs, ignore_index=True)
        test_df = pd.concat(test_dfs, ignore_index=True)
    else:
        # Simple temporal split if no battery_id
        n = len(df)
        train_end = int(n * (1 - val_split - test_split))
        val_end = int(n * (1 - test_split))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
    
    return train_df, val_df, test_df


def load_battery_data(batch_size=32, validation_split=0.1, test_split=0.15, max_samples=None):
    """
    Load and preprocess NASA Battery Dataset with improved feature engineering.

    Args:
        batch_size: Batch size for data loaders
        validation_split: Fraction of training data for validation
        test_split: Fraction of total data for testing
        max_samples: Maximum number of samples to use (for quick testing)

    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        input_dim: Number of input features
        scaler: Fitted scaler with normalization parameters
    """
    print("Loading NASA Battery Dataset from Kaggle...")
    
    # Download dataset from Kaggle
    # The dataset contains multiple CSV files with battery test data
    try:
        # Load the dataset - we'll use the metadata file first to understand structure
        path = kagglehub.dataset_download("patrickfleith/nasa-battery-dataset")
        print(f"Dataset downloaded to: {path}")
        
        # List all files in the dataset
        dataset_path = Path(path)
        csv_files = list(dataset_path.glob("*.csv"))
        
        if not csv_files:
            raise FileNotFoundError("No CSV files found in the dataset")
        
        print(f"Found {len(csv_files)} CSV files:")
        for f in csv_files[:5]:  # Print first 5
            print(f"  - {f.name}")
        
        # Load the first CSV file as an example (or combine multiple files)
        # Typically the dataset has files like: B0005.csv, B0006.csv, etc.
        # Each file contains: cycle, voltage, current, temperature, capacity, etc.
        
        all_data = []
        # Use all available battery files for better training data
        for i, csv_file in enumerate(csv_files):
            try:
                df = pd.read_csv(csv_file)
                df['battery_id'] = i  # Add battery identifier
                print(f"Loaded {csv_file.name}: {df.shape[0]} rows, {df.shape[1]} columns")
                all_data.append(df)
            except Exception as e:
                print(f"Warning: Could not load {csv_file.name}: {e}")
        
        if not all_data:
            raise ValueError("No data could be loaded from CSV files")
        
        # Combine all battery data
        df = pd.concat(all_data, ignore_index=True)
        print(f"Combined dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        
    except Exception as e:
        print(f"Error loading from Kaggle: {e}")
        print("Creating synthetic battery data for testing...")
        # Fallback: Create synthetic battery data for testing
        df = create_synthetic_battery_data(n_samples=1000)
    
    # Preprocess data
    df = preprocess_battery_data(df)
    
    # Engineer features (physics-informed)
    print("\nEngineering features...")
    df = engineer_battery_features(df)
    
    # Create RUL target if doesn't exist
    if 'RUL' not in df.columns and 'cycle' in df.columns:
        if 'battery_id' in df.columns:
            # Calculate RUL per battery
            def calc_rul(group):
                max_cycle = group['cycle'].max()
                return max_cycle - group['cycle']
            df['RUL'] = df.groupby('battery_id', group_keys=False).apply(calc_rul).reset_index(drop=True)
        else:
            max_cycle = df['cycle'].max()
            df['RUL'] = max_cycle - df['cycle']
    
    # Limit samples if specified (for quick testing)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"Limited to {max_samples} samples for testing")
    
    # Separate features and target
    exclude_cols = ['RUL', 'SOH', 'battery_id', 'cycle', 'time']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Select top features by correlation with RUL
    correlations = df[feature_cols].corrwith(df['RUL']).abs()
    top_features = correlations.nlargest(min(12, len(feature_cols))).index.tolist()
    
    print(f"\nTop features by correlation with RUL:")
    for feat in top_features:
        print(f"  - {feat}: {correlations[feat]:.3f}")
    
    feature_cols = top_features
    
    # Temporal split (train on early cycles, test on late cycles)
    print("\nPerforming temporal train/val/test split...")
    train_df, val_df, test_df = temporal_train_test_split(df, validation_split, test_split)
    
    X_train = train_df[feature_cols].values
    y_train = train_df['RUL'].values
    
    X_val = val_df[feature_cols].values
    y_val = val_df['RUL'].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df['RUL'].values
    
    print(f"\nFeatures: {feature_cols}")
    print(f"Input dimension: {len(feature_cols)}")
    print(f"Target range: [{y_train.min():.2f}, {y_train.max():.2f}]")
    
    # Use RobustScaler (handles outliers better)
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Scale to [0, 1] range for first-to-fire encoding
    X_min = X_train_scaled.min(axis=0)
    X_max = X_train_scaled.max(axis=0)
    X_train_normalized = np.clip((X_train_scaled - X_min) / (X_max - X_min + 1e-8), 0, 1)
    X_val_normalized = np.clip((X_val_scaled - X_min) / (X_max - X_min + 1e-8), 0, 1)
    X_test_normalized = np.clip((X_test_scaled - X_min) / (X_max - X_min + 1e-8), 0, 1)
    
    # Normalize target to [0, 1] for training stability
    y_min, y_max = y_train.min(), y_train.max()
    y_train_normalized = (y_train - y_min) / (y_max - y_min + 1e-8)
    y_val_normalized = (y_val - y_min) / (y_max - y_min + 1e-8)
    y_test_normalized = (y_test - y_min) / (y_max - y_min + 1e-8)
    
    # Use normalized arrays
    X_train = X_train_normalized
    X_val = X_val_normalized
    X_test = X_test_normalized
    y_train = y_train_normalized
    y_val = y_val_normalized
    y_test = y_test_normalized
    
    # Convert to PyTorch tensors
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train).unsqueeze(1)
    X_val = torch.FloatTensor(X_val)
    y_val = torch.FloatTensor(y_val).unsqueeze(1)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test).unsqueeze(1)
    
    # Create datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Store normalization parameters in scaler object for later use
    scaler.y_min = y_min
    scaler.y_max = y_max
    scaler.X_min = X_min
    scaler.X_max = X_max
    scaler.feature_names = feature_cols
    
    return train_loader, val_loader, test_loader, len(feature_cols), scaler


def create_synthetic_battery_data(n_samples=1000):
    """
    Create synthetic battery data for testing when Kaggle dataset is unavailable.
    
    Args:
        n_samples: Number of samples to generate
    
    Returns:
        DataFrame with synthetic battery features
    """
    np.random.seed(42)
    
    # Simulate battery degradation over cycles
    cycles = np.arange(n_samples)
    
    # Features that degrade over time
    capacity = 2.0 - 0.001 * cycles + np.random.normal(0, 0.02, n_samples)  # Ah
    voltage = 4.2 - 0.0005 * cycles + np.random.normal(0, 0.01, n_samples)  # V
    current = 1.5 + np.random.normal(0, 0.1, n_samples)  # A
    temperature = 25 + 5 * np.sin(cycles / 50) + np.random.normal(0, 2, n_samples)  # °C
    resistance = 0.05 + 0.00005 * cycles + np.random.normal(0, 0.002, n_samples)  # Ohm
    
    # RUL (Remaining Useful Life) - decreases as battery ages
    max_cycles = n_samples
    RUL = max_cycles - cycles
    
    df = pd.DataFrame({
        'cycle': cycles,
        'capacity': capacity,
        'voltage': voltage,
        'current': current,
        'temperature': temperature,
        'resistance': resistance,
        'RUL': RUL
    })
    
    return df


def preprocess_battery_data(df):
    """
    Preprocess battery data: handle missing values, select features.
    
    Args:
        df: Raw battery dataframe
    
    Returns:
        Preprocessed dataframe
    """
    # Drop rows with missing values
    df = df.dropna()
    
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df = df[numeric_cols]
    
    # Remove any infinite values
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    return df


def train_epoch(model, dataloader, optimizer, criterion, device, num_steps):
    """
    Train for one epoch.

    Args:
        model: SNN model
        dataloader: Training data loader
        optimizer: Optimizer
        criterion: Loss function (MSE for regression)
        device: Device to train on
        num_steps: Number of simulation time steps

    Returns:
        avg_loss: Average loss for the epoch
        rmse: Root mean squared error
    """
    model.train()
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for features, targets in dataloader:
        features = features.to(device)
        targets = targets.to(device)

        # Encode input using first-to-fire
        features_encoded = encode_first_to_fire(features, num_steps=num_steps)

        # Forward pass
        out_rec = model(features_encoded)

        # Decode output (mean over time)
        predictions = decode_first_to_fire_regression(out_rec, num_steps, training=True)

        # Compute MSE loss
        loss = criterion(predictions, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        all_predictions.append(predictions.detach().cpu())
        all_targets.append(targets.cpu())

    # Compute metrics
    avg_loss = total_loss / len(dataloader)
    all_predictions = torch.cat(all_predictions, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    rmse = np.sqrt(np.mean((all_predictions - all_targets) ** 2))

    return avg_loss, rmse


def evaluate(model, dataloader, criterion, device, num_steps):
    """
    Evaluate model on validation or test set.

    Args:
        model: SNN model
        dataloader: Data loader
        criterion: Loss function
        device: Device to evaluate on
        num_steps: Number of simulation time steps

    Returns:
        avg_loss: Average loss
        rmse: Root mean squared error
        mae: Mean absolute error
    """
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for features, targets in dataloader:
            features = features.to(device)
            targets = targets.to(device)

            # Encode input
            features_encoded = encode_first_to_fire(features, num_steps=num_steps)

            # Forward pass
            out_rec = model(features_encoded)

            # Decode to predictions
            predictions = decode_first_to_fire_regression(out_rec, num_steps, training=False)

            # Compute loss
            loss = criterion(predictions, targets)

            # Accumulate metrics
            total_loss += loss.item()
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    # Compute metrics
    avg_loss = total_loss / len(dataloader)
    all_predictions = torch.cat(all_predictions, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    rmse = np.sqrt(np.mean((all_predictions - all_targets) ** 2))
    mae = np.mean(np.abs(all_predictions - all_targets))

    return avg_loss, rmse, mae


def plot_training_curves(train_losses, train_rmses, val_losses, val_rmses, save_path):
    """
    Plot training and validation curves.

    Args:
        train_losses: List of training losses
        train_rmses: List of training RMSEs
        val_losses: List of validation losses
        val_rmses: List of validation RMSEs
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(train_losses, label="Train Loss", linewidth=2)
    axes[0].plot(val_losses, label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # RMSE curves
    axes[1].plot(train_rmses, label="Train RMSE", linewidth=2)
    axes[1].plot(val_rmses, label="Val RMSE", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Training and Validation RMSE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Training curves saved to {save_path}")


def plot_predictions(model, dataloader, device, num_steps, save_path, scaler):
    """
    Plot predicted vs actual RUL values.

    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        num_steps: Number of simulation time steps
        save_path: Path to save the plot
        scaler: Scaler with normalization parameters
    """
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for features, targets in dataloader:
            features = features.to(device)
            features_encoded = encode_first_to_fire(features, num_steps=num_steps)

            out_rec = model(features_encoded)
            predictions = decode_first_to_fire_regression(out_rec, num_steps, training=False)

            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    all_predictions = torch.cat(all_predictions, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    # Denormalize predictions and targets
    all_predictions_denorm = all_predictions * (scaler.y_max - scaler.y_min) + scaler.y_min
    all_targets_denorm = all_targets * (scaler.y_max - scaler.y_min) + scaler.y_min

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter plot: predicted vs actual
    axes[0].scatter(all_targets_denorm, all_predictions_denorm, alpha=0.5, s=20)
    axes[0].plot(
        [all_targets_denorm.min(), all_targets_denorm.max()],
        [all_targets_denorm.min(), all_targets_denorm.max()],
        "r--",
        linewidth=2,
        label="Perfect prediction",
    )
    axes[0].set_xlabel("Actual RUL")
    axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title("Predicted vs Actual RUL")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residual plot
    residuals = all_predictions_denorm - all_targets_denorm
    axes[1].scatter(all_targets_denorm, residuals, alpha=0.5, s=20)
    axes[1].axhline(y=0, color="r", linestyle="--", linewidth=2)
    axes[1].set_xlabel("Actual RUL")
    axes[1].set_ylabel("Residual (Predicted - Actual)")
    axes[1].set_title("Residual Plot")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Prediction plots saved to {save_path}")


def main():
    """Main training loop with optimized hyperparameters."""
    # Configuration - Optimized for accuracy while keeping verification tractable
    config = {
        "num_epochs": 150,  # Increased for better convergence
        "batch_size": 32,
        "learning_rate": 1e-3,
        "beta": 0.95,  # LIF decay constant
        "num_steps": 25,  # Keep at 25 for verification tractability
        "validation_split": 0.15,  # Slightly more validation data
        "test_split": 0.15,
        "save_interval": 25,
        "checkpoint_dir": "examples/Battery_examples/checkpoints",
        "output_dir": "examples/Battery_examples/outputs",
        "max_samples": None,  # Use all available data for best accuracy
    }

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["output_dir"], exist_ok=True)

    # Set device (CUDA > MPS > CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load data
    print("\nLoading NASA Battery Dataset...")
    train_loader, val_loader, test_loader, input_dim, scaler = load_battery_data(
        batch_size=config["batch_size"],
        validation_split=config["validation_split"],
        test_split=config["test_split"],
        max_samples=config["max_samples"],
    )

    # Initialize model
    print(f"\nInitializing model with input_dim={input_dim}...")
    model = SNNBatteryRegressor(
        input_dim=input_dim,
        beta=config["beta"],
        num_steps=config["num_steps"]
    )
    model = model.to(device)

    # Note: Weight initialization now handled in model's _initialize_weights()

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )

    # Learning rate scheduler - ReduceLROnPlateau for adaptive learning
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        verbose=True,
        min_lr=1e-6
    )

    # Training loop
    print(f"\nTraining for {config['num_epochs']} epochs...")
    print("-" * 80)

    train_losses = []
    train_rmses = []
    val_losses = []
    val_rmses = []
    best_val_rmse = float("inf")
    patience = 30  # Increased patience for better convergence
    patience_counter = 0

    for epoch in range(1, config["num_epochs"] + 1):
        # Train
        train_loss, train_rmse = train_epoch(
            model, train_loader, optimizer, criterion, device, config["num_steps"]
        )
        train_losses.append(train_loss)
        train_rmses.append(train_rmse)

        # Validate
        val_loss, val_rmse, val_mae = evaluate(
            model, val_loader, criterion, device, config["num_steps"]
        )
        val_losses.append(val_loss)
        val_rmses.append(val_rmse)

        # Learning rate step (ReduceLROnPlateau needs metric)
        scheduler.step(val_rmse)
        current_lr = optimizer.param_groups[0]["lr"]

        # Print progress
        print(
            f"Epoch {epoch:3d}/{config['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train RMSE: {train_rmse:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val RMSE: {val_rmse:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping check
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0

            # Save best model
            best_path = f"{config['checkpoint_dir']}/snn_battery_best.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_rmse": val_rmse,
                    "config": config,
                    "input_dim": input_dim,
                    "scaler": scaler,
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # Save checkpoint periodically
        if epoch % config["save_interval"] == 0:
            checkpoint_path = f"{config['checkpoint_dir']}/snn_battery_epoch_{epoch}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_rmse": val_rmse,
                    "config": config,
                    "input_dim": input_dim,
                    "scaler": scaler,
                },
                checkpoint_path,
            )
            print(f"  → Checkpoint saved: {checkpoint_path}")

    # Save final model
    final_path = f"{config['checkpoint_dir']}/snn_battery_final.pth"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_losses[-1],
            "val_loss": val_losses[-1],
            "val_rmse": val_rmses[-1],
            "config": config,
            "input_dim": input_dim,
            "scaler": scaler,
        },
        final_path,
    )
    print(f"\nFinal model saved: {final_path}")

    # Load best model for evaluation
    print(f"\nLoading best model (val RMSE: {best_val_rmse:.4f})...")
    checkpoint = torch.load(best_path)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Test evaluation
    print("\nEvaluating on test set...")
    test_loss, test_rmse, test_mae = evaluate(
        model, test_loader, criterion, device, config["num_steps"]
    )
    print(f"Test Loss: {test_loss:.4f} | Test RMSE: {test_rmse:.4f} | Test MAE: {test_mae:.4f}")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Training curves
    plot_training_curves(
        train_losses,
        train_rmses,
        val_losses,
        val_rmses,
        save_path=f"{config['output_dir']}/training_curves.png",
    )

    # Prediction plots
    plot_predictions(
        model,
        test_loader,
        device,
        config["num_steps"],
        save_path=f"{config['output_dir']}/predictions.png",
        scaler=scaler,
    )

    print("\n" + "=" * 80)
    print("Training Complete!")
    print(f"Best Validation RMSE: {best_val_rmse:.4f}")
    print(f"Final Test RMSE: {test_rmse:.4f}")
    print(f"Final Test MAE: {test_mae:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
