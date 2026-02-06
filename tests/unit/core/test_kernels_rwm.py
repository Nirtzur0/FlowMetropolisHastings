from __future__ import annotations

import pytest
import torch

from diffmcmc.core.kernels import RWMKernel


pytestmark = pytest.mark.unit


def test_rwmkernel_propose__symmetric_gaussian__log_q_ratio_is_zero_scalar() -> None:
    # Arrange
    kernel = RWMKernel(scale=0.1)
    x = torch.zeros(3)

    def log_prob(z: torch.Tensor) -> torch.Tensor:
        return -(z**2).sum()

    # Act
    _, log_q_ratio = kernel.propose(x, log_prob)

    # Assert
    assert isinstance(log_q_ratio, torch.Tensor)
    assert log_q_ratio.shape == ()
    assert float(log_q_ratio) == 0.0

