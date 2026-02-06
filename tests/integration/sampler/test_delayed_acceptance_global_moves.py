from __future__ import annotations

import pytest
import torch

from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.proposal.flow import FlowProposal
from diffmcmc.targets.mog import GaussianMixtureTarget
from tests.helpers.assertions import assert_in_range, assert_missing_rate, assert_required_fields


pytestmark = pytest.mark.integration


def test_diffusion_mh_run__delayed_acceptance_global_moves__stats_and_invariants_hold() -> None:
    # Arrange
    target = GaussianMixtureTarget(dim=2, centers=[[-3.0, -3.0], [3.0, 3.0]], scale=1.0)
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=True, mixture_prob=0.1, broad_scale=3.0)
    sampler = DiffusionMH(
        log_prob_fn=target.log_prob,
        dim=2,
        local_kernel=RWMKernel(scale=0.5),
        global_proposal=flow,
        p_global=0.4,
        device="cpu",
        inference_mode="approx",
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(2), num_steps=80, warmup=0, seed=123, progress=False)

    # Assert
    assert chain.shape == (80, 2)
    assert_missing_rate(chain, max_rate=0.0, context="delayed-acceptance chain")
    assert_required_fields(
        stats,
        [
            "attempts_global",
            "accept_global_stage1",
            "accept_global",
            "total_time_sec",
            "ess_per_sec",
        ],
        context="delayed-acceptance stats schema",
    )
    assert stats["attempts_global"] > 0
    assert stats["accept_global"] <= stats["accept_global_stage1"] <= stats["attempts_global"]
    assert_in_range(stats["total_time_sec"], min=0.0, context="total_time_sec")

