from __future__ import annotations

import numpy as np
import pytest

from diffmcmc.diagnostics.metrics import compute_rhat_rank_normalized


pytestmark = pytest.mark.unit


def test_rhat_rank_normalized__identical_chains__returns_one() -> None:
    # Arrange
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 200, 3))
    chains = np.repeat(base, 4, axis=0)

    # Act
    rhat = compute_rhat_rank_normalized(chains)

    # Assert
    assert np.allclose(rhat, 1.0, atol=1e-6)


def test_rhat_rank_normalized__bad_shape__raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        compute_rhat_rank_normalized(np.zeros((10, 2)))

