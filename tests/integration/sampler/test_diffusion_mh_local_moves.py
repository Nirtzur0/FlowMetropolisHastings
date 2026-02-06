from __future__ import annotations

import numpy as np
import pytest
import torch

from diffmcmc.core.kernels import RWMKernel, MALAKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.targets.banana import BananaTarget
from tests.helpers.assertions import assert_missing_rate


pytestmark = pytest.mark.integration


def test_diffusion_mh_run__local_rwm_only__returns_finite_chain_and_no_global_attempts() -> None:
    # Arrange
    target = BananaTarget(dim=2)
    sampler = DiffusionMH(
        log_prob_fn=target.log_prob,
        dim=2,
        local_kernel=RWMKernel(scale=0.1),
        global_proposal=None,
        p_global=0.0,  # pure local
        inference_mode="approx",
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(2), num_steps=40, warmup=5, seed=123, progress=False)

    # Assert
    assert chain.shape == (40, 2)
    assert stats["attempts_global"] == 0
    assert stats["attempts_local"] == 45
    assert_missing_rate(chain, max_rate=0.0, context="local RWM chain")


def test_diffusion_mh_run__local_mala_only__returns_finite_chain() -> None:
    # Arrange
    target = BananaTarget(dim=2)
    sampler = DiffusionMH(
        log_prob_fn=target.log_prob,
        dim=2,
        local_kernel=MALAKernel(step_size=0.2),
        global_proposal=None,
        p_global=0.0,  # pure local
        inference_mode="approx",
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(2), num_steps=30, warmup=5, seed=123, progress=False)

    # Assert
    assert chain.shape == (30, 2)
    assert stats["attempts_global"] == 0
    assert np.isfinite(chain).all()

