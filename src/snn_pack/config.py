"""
Configuration file for SNN training and adversarial testing
"""
import random
import numpy as np
import torch
from snntorch import (
    surrogate,
)

# Global seed for reproducibility
SEED = 43
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Training hyperparameters
BATCH_SIZE = 64
NUM_EPOCHS = 14
NUM_STEPS = 40  # Number of time steps per forward pass of the SNN
LEARNING_RATE = 1e-3
BETA = 0.5  # LIF membrane decay constant
SPIKE_GRAD = surrogate.fast_sigmoid()
N_CLASSES = 10

# Device setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# PGD attack parameters
PGD_PARAMS = {
    "eps": 1.0 / 255.0 * 2.0,
    "alpha": 0.01,
    "num_steps": 1,
    "targeted": False,
}
