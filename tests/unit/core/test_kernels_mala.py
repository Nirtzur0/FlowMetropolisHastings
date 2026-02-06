from __future__ import annotations

import pytest
import torch

from diffmcmc.core.kernels import MALAKernel


pytestmark = pytest.mark.unit


def test_malakernel_propose__finite_gradients__returns_finite_log_q_ratio() -> None:
    # Arrange
    kernel = MALAKernel(step_size=0.25)
    x = torch.zeros(2)

    def log_prob(z: torch.Tensor) -> torch.Tensor:
        # Standard normal up to constant.
        return -0.5 * (z**2).sum()

    # Act
    proposed, log_q_ratio = kernel.propose(x, log_prob)

    # Assert
    assert proposed.shape == x.shape
    assert torch.isfinite(proposed).all()
    assert log_q_ratio.shape == ()
    assert torch.isfinite(log_q_ratio)


def test_malakernel_propose__nan_gradients__falls_back_to_zero_grad_and_stays_finite() -> None:
    # Arrange
    kernel = MALAKernel(step_size=0.25)
    x = torch.zeros(2)

    def log_prob(z: torch.Tensor) -> torch.Tensor:
        # Force NaN gradient w.r.t. z: sqrt(z[0]) at z=0 has inf/NaN derivative.
        return torch.sqrt(z[0])

    # Act
    proposed, log_q_ratio = kernel.propose(x, log_prob)

    # Assert
    assert proposed.shape == x.shape
    assert torch.isfinite(proposed).all()
    assert log_q_ratio.shape == ()
    assert torch.isfinite(log_q_ratio)

