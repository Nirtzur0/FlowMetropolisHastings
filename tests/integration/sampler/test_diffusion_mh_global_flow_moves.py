from __future__ import annotations

import pytest
import torch

from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.proposal.flow import FlowProposal
from diffmcmc.targets.banana import BananaTarget
from tests.helpers.assertions import assert_in_range, assert_missing_rate


pytestmark = pytest.mark.integration


def test_diffusion_mh_run__with_flow_global_proposal__attempts_global_positive_and_chain_finite() -> None:
    # Arrange
    target = BananaTarget(dim=2)
    flow = FlowProposal(dim=2, deterministic_trace=True)
    sampler = DiffusionMH(
        log_prob_fn=target.log_prob,
        dim=2,
        local_kernel=RWMKernel(scale=0.1),
        global_proposal=flow,
        p_global=0.5,
        inference_mode="approx",
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(2), num_steps=60, warmup=10, seed=123, progress=False)

    # Assert
    assert chain.shape == (60, 2)
    assert stats["attempts_global"] > 0
    assert stats["attempts_local"] > 0
    assert stats["accept_global"] <= stats["accept_global_stage1"] <= stats["attempts_global"]
    assert_missing_rate(chain, max_rate=0.0, context="flow global chain")

    # Rates are sanity ranges, not performance expectations.
    global_rate = stats["accept_global"] / max(1, stats["attempts_global"])
    assert_in_range(global_rate, min=0.0, max=1.0, context="accept_global rate")

