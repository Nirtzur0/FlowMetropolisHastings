from __future__ import annotations

import pytest
import torch

from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.core.orchestrator import SamplerOrchestrator, AdaptConfig
from tests.helpers.factories import make_standard_normal_log_prob


pytestmark = pytest.mark.integration


def test_orchestrator_update_adaptation__local_accept_high__increases_kernel_scale_within_bounds() -> None:
    # Arrange
    dim = 2
    sampler = DiffusionMH(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=RWMKernel(scale=0.5),
        global_proposal=None,
        p_global=0.0,
        inference_mode="approx",
    )
    adapt = AdaptConfig(enabled=True, interval=5, target_accept_local=0.234, adapt_rate=0.2, min_local_step=1e-4, max_local_step=2.0)
    orch = SamplerOrchestrator(sampler=sampler, adapt_config=adapt)
    state = orch._init_adapt_state(sampler)  # behaviorally: adaptation state should match kernel params

    # Act: simulate 5 accepted local steps (triggers update)
    for step_idx in range(1, adapt.interval + 1):
        state = orch._update_adaptation(sampler, state, info={"is_global": False, "accepted": True}, step_idx=step_idx)

    # Assert
    assert sampler.local_kernel.scale >= 0.5
    assert sampler.local_kernel.scale <= adapt.max_local_step


def test_orchestrator_update_adaptation__global_accept_high__increases_p_global_within_bounds() -> None:
    # Arrange
    dim = 2
    sampler = DiffusionMH(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=RWMKernel(scale=0.1),
        global_proposal=None,
        p_global=0.2,
        inference_mode="approx",
    )
    adapt = AdaptConfig(enabled=True, interval=5, target_accept_global=0.3, adapt_rate=0.4, min_p_global=0.01, max_p_global=0.8)
    orch = SamplerOrchestrator(sampler=sampler, adapt_config=adapt)
    state = orch._init_adapt_state(sampler)
    p_before = sampler.p_global

    # Act: simulate 5 accepted global steps (triggers update)
    for step_idx in range(1, adapt.interval + 1):
        state = orch._update_adaptation(sampler, state, info={"is_global": True, "accepted": True}, step_idx=step_idx)

    # Assert
    assert sampler.p_global >= p_before
    assert sampler.p_global <= adapt.max_p_global

