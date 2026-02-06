from __future__ import annotations

import pytest
import torch

from tests.helpers.assertions import assert_required_fields
from tests.helpers.factories import make_sampler, make_rwm_kernel, make_standard_normal_log_prob


pytestmark = pytest.mark.unit


def test_diffusion_mh_run__happy_path__stats_has_required_fields() -> None:
    # Arrange
    dim = 2
    sampler = make_sampler(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=make_rwm_kernel(scale=0.1),
        global_proposal=None,
        p_global=0.0,
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(dim), num_steps=5, warmup=0, seed=123, progress=False)

    # Assert
    assert chain.shape == (5, dim)
    assert_required_fields(
        stats,
        [
            "accept_local",
            "accept_global",
            "accept_global_stage1",
            "attempts_local",
            "attempts_global",
            "total_time_sec",
            "ess_min",
            "ess_per_sec",
        ],
        context="DiffusionMH.run stats schema",
    )

