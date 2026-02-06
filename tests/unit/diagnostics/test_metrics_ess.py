from __future__ import annotations

import numpy as np
import pytest

from diffmcmc.diagnostics.metrics import compute_ess


pytestmark = pytest.mark.unit


def test_compute_ess__constant_chain__returns_one_per_dim() -> None:
    # Arrange
    chain = np.zeros((100, 2))

    # Act
    ess = compute_ess(chain)

    # Assert
    assert np.all(ess == 1.0)

