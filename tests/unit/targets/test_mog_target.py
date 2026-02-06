from __future__ import annotations

import pytest
import torch

from diffmcmc.targets.mog import GaussianMixtureTarget
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def test_mog_target_log_prob__batch_input__returns_vector() -> None:
    # Arrange
    seed_all(0)
    target = GaussianMixtureTarget(dim=2, centers=[[-3.0, -3.0], [3.0, 3.0]], scale=1.0)
    x = torch.randn(7, 2)

    # Act
    lp = target.log_prob(x)

    # Assert
    assert lp.shape == (7,)
    assert torch.isfinite(lp).all()


def test_mog_target_log_prob__near_mode_vs_far__near_is_higher() -> None:
    # Arrange
    target = GaussianMixtureTarget(dim=2, centers=[[-3.0, -3.0], [3.0, 3.0]], scale=1.0)
    near = torch.tensor([[-3.0, -3.0]])
    far = torch.tensor([[20.0, 20.0]])

    # Act
    lp_near = target.log_prob(near)
    lp_far = target.log_prob(far)

    # Assert
    assert float(lp_near) > float(lp_far)

