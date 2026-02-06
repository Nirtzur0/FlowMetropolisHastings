from __future__ import annotations

import numpy as np
import pytest
import torch

from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.core.orchestrator import SamplerOrchestrator
from tests.helpers.factories import make_standard_normal_log_prob


pytestmark = pytest.mark.integration


def test_orchestrator_run_chains__two_chains__returns_stacked_chains_and_rhat() -> None:
    # Arrange
    dim = 3
    sampler = DiffusionMH(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=RWMKernel(scale=0.1),
        global_proposal=None,
        p_global=0.0,
        inference_mode="approx",
    )
    orch = SamplerOrchestrator(sampler=sampler)

    # Act
    result = orch.run_chains(
        initial_xs=[torch.zeros(dim), torch.ones(dim) * 0.1],
        num_steps=15,
        warmup=0,
        seeds=[1, 2],
        progress=False,
        compute_diagnostics=True,
    )

    # Assert
    assert result.chains.shape == (2, 15, dim)
    rhat = result.diagnostics["rhat_rank_normalized"]
    assert rhat.shape == (dim,)
    assert np.isfinite(rhat).all()
    assert (rhat >= 1.0).all()

