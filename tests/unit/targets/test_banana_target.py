from __future__ import annotations

import math

import pytest
import torch

from diffmcmc.targets.banana import BananaTarget
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def test_banana_target_log_prob__batch_input__returns_vector() -> None:
    # Arrange
    seed_all(0)
    target = BananaTarget(dim=2, b=0.1)
    x = torch.randn(11, 2)

    # Act
    lp = target.log_prob(x)

    # Assert
    assert lp.shape == (11,)
    assert torch.isfinite(lp).all()


def test_banana_target_log_prob__origin__matches_warped_gaussian_constant() -> None:
    # Arrange
    target = BananaTarget(dim=2, b=0.1)
    x = torch.zeros(1, 2)

    # Act
    lp = target.log_prob(x)

    # Assert
    # term1=0, term2=0 so lp = -log(2*pi)
    expected = -math.log(2.0 * math.pi)
    assert torch.allclose(lp, torch.tensor([expected], dtype=lp.dtype), atol=1e-6)

