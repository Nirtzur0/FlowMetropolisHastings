from __future__ import annotations

import numpy as np
import pytest
import torch

from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.proposal.flow import FlowProposal


pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_diffusion_mh_run__standard_normal_1d__empirical_mean_and_std_reasonable() -> None:
    # Arrange
    def log_prob(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.sum(x**2, dim=-1) - 0.5 * np.log(2 * np.pi)

    dim = 1
    flow = FlowProposal(
        dim=dim,
        step_size=0.2,
        integrator="euler",
        deterministic_trace=True,
        mixture_prob=0.2,
        broad_scale=2.0,
    )
    sampler = DiffusionMH(
        log_prob_fn=log_prob,
        dim=dim,
        local_kernel=RWMKernel(scale=1.0),
        global_proposal=flow,
        p_global=0.2,
        inference_mode="approx",
    )

    # Act
    n_samples = 400
    chain, _ = sampler.run(torch.zeros(dim), n_samples, warmup=150, seed=999, progress=False)
    samples = chain.reshape(-1)

    # Assert
    mean = float(np.mean(samples))
    std = float(np.std(samples))
    assert abs(mean) < 0.25, f"mean={mean}"
    assert abs(std - 1.0) < 0.25, f"std={std}"

