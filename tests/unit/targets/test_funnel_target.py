from __future__ import annotations

import numpy as np
import pytest
import torch

from diffmcmc.targets.funnel import FunnelTarget
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def test_funnel_target_log_prob__batch_input__returns_vector() -> None:
    # Arrange
    seed_all(0)
    target = FunnelTarget(dim=5)
    x = torch.randn(10, 5)

    # Act
    log_prob = target.log_prob(x)

    # Assert
    assert log_prob.shape == (10,)


def test_funnel_target_log_prob__known_point__matches_manual_calculation() -> None:
    # Arrange
    dim = 4
    target = FunnelTarget(dim=dim)
    x = torch.zeros(1, dim)

    # Act
    log_prob = target.log_prob(x)

    # Assert
    expected = -np.log(3) - 0.5 * dim * np.log(2 * np.pi)
    assert torch.isclose(log_prob, torch.tensor(expected, dtype=torch.float32), atol=1e-5)


def test_funnel_target_log_prob__backprop__produces_finite_grads() -> None:
    # Arrange
    seed_all(0)
    target = FunnelTarget(dim=3)
    x = torch.randn(1, 3, requires_grad=True)

    # Act
    log_prob = target.log_prob(x)
    log_prob.backward()

    # Assert
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

