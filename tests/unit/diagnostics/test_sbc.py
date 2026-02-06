from __future__ import annotations

import numpy as np
import pytest

from diffmcmc.diagnostics.sbc import run_sbc


pytestmark = pytest.mark.unit


def test_run_sbc__conjugate_gaussian_posterior__rank_mean_near_middle() -> None:
    # Arrange
    def prior_sampler(rng: np.random.Generator) -> float:
        return float(rng.normal(0.0, 1.0))

    def simulate_data(theta: float, rng: np.random.Generator) -> float:
        return float(rng.normal(theta, 1.0))

    def posterior_sampler(y: float, rng: np.random.Generator, n: int) -> np.ndarray:
        mu = 0.5 * y
        sigma = np.sqrt(0.5)
        return rng.normal(mu, sigma, size=n)

    num_replications = 50
    num_posterior_samples = 200

    # Act
    ranks = run_sbc(
        prior_sampler,
        simulate_data,
        posterior_sampler,
        num_replications=num_replications,
        num_posterior_samples=num_posterior_samples,
        seed=123,
    )

    # Assert
    mean_rank = float(np.mean(ranks))
    assert abs(mean_rank - num_posterior_samples / 2) < 25

