"""
Core utilities for the SNN package
"""

import random
import torch
import torch.nn as nn
from torch.utils.data import (
    DataLoader,
)
from torchvision import (
    datasets,
    transforms,
)
from snntorch import (
    utils,
)

from .config import (
    SEED,
    N_CLASSES,
)


def get_device():
    """Get the current device (CUDA/CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data_loaders(
    batch_size: int,
):
    """
    Returns train and test DataLoader objects for MNIST.

    Args:
        batch_size: Batch size for data loaders

    Returns:
        tuple: (train_loader, test_loader)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.1307,),
                (0.3081,),
            ),
        ]
    )

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )

    return (
        train_loader,
        test_loader,
    )


def get_samples(
    num_samples: int,
    data_loader: DataLoader,
    seed: int = SEED,
):
    """
    Extract random samples from dataset.

    Args:
        num_samples: Number of samples to extract
        data_loader: DataLoader to sample from
        seed: Random seed for reproducibility

    Returns:
        tuple: (images, labels) tensors
    """
    dataset = data_loader.dataset
    rng = random.Random(seed)  # local RNG
    indices = rng.sample(
        range(len(dataset)),
        k=num_samples,
    )

    (
        imgs,
        labs,
    ) = (
        [],
        [],
    )
    for idx in indices:
        (
            img,
            lab,
        ) = dataset[idx]
        imgs.append(img)
        labs.append(lab)
    images = torch.stack(
        imgs,
        dim=0,
    )
    labels = torch.tensor(
        labs,
        dtype=torch.long,
    )
    return (
        images,
        labels,
    )


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    alpha: float,
    iters: int,
    num_steps: int,
    device: torch.device,
):
    """
    Projected Gradient Descent (PGD) adversarial attack for SNNs.

    Args:
        model: SNN model to attack
        images: Input images
        labels: True labels
        eps: Maximum perturbation magnitude
        alpha: Step size for each iteration
        iters: Number of PGD iterations
        num_steps: Number of time steps for SNN forward pass
        device: Device to run computation on

    Returns:
        torch.Tensor: Adversarial examples
    """
    # original images
    orig = images.detach().to(device)
    adv = orig.clone().requires_grad_(True).to(device)
    model.to(device)

    for _ in range(iters):
        utils.reset(model)  # reset SNN state

        # run SNN for num_steps, accumulate spikes
        spike_sum = torch.zeros(
            adv.size(0),
            N_CLASSES,
            device=device,
        )
        for _ in range(num_steps):
            spk = model(adv)
            spike_sum += spk
        logits = spike_sum / num_steps

        loss = nn.CrossEntropyLoss()(
            logits,
            labels,
        )
        model.zero_grad()
        loss.backward()  # fresh graph each iteration
        grad = adv.grad.data.sign()

        # PGD step
        adv = adv + alpha * grad
        delta = torch.clamp(
            adv - orig,
            -eps,
            eps,
        )
        adv = (
            torch.clamp(
                orig + delta,
                0.0,
                1.0,
            )
            .detach()
            .requires_grad_(True)
        )

    return adv.detach()
