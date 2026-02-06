from __future__ import annotations

import pytest
import torch

from tests.helpers.assertions import assert_in_range
from tests.helpers.factories import make_sampler, make_rwm_kernel, make_standard_normal_log_prob


pytestmark = pytest.mark.unit


def test_sampler_stats__happy_path__rates_and_times_in_expected_ranges() -> None:
    # Arrange
    dim = 2
    num_steps = 30
    warmup = 10
    sampler = make_sampler(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=make_rwm_kernel(scale=0.3),
        global_proposal=None,
        p_global=0.0,
    )

    # Act
    _, stats = sampler.run(initial_x=torch.zeros(dim), num_steps=num_steps, warmup=warmup, seed=123, progress=False)

    # Assert
    assert_in_range(stats["attempts_local"], min=0, context="attempts_local")
    assert_in_range(stats["attempts_global"], min=0, context="attempts_global")
    assert stats["attempts_local"] + stats["attempts_global"] == num_steps + warmup

    local_rate = stats["accept_local"] / max(1, stats["attempts_local"])
    global_rate = stats["accept_global"] / max(1, stats["attempts_global"])
    stage1_rate = stats["accept_global_stage1"] / max(1, stats["attempts_global"])
    assert_in_range([local_rate, global_rate, stage1_rate], min=0.0, max=1.0, context="accept rates")

    assert_in_range(stats["total_time_sec"], min=0.0, context="total_time_sec")
    assert_in_range(stats["ess_min"], min=1.0, context="ess_min")
    assert_in_range(stats["ess_per_sec"], min=0.0, context="ess_per_sec")

