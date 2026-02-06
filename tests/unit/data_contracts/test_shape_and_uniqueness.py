from __future__ import annotations

import pytest
import torch

from tests.helpers.assertions import assert_unique
from tests.helpers.factories import make_sampler, make_rwm_kernel, make_standard_normal_log_prob


pytestmark = pytest.mark.unit


def test_diffusion_mh_run__given_dim_and_steps__chain_shape_matches_contract() -> None:
    # Arrange
    dim = 4
    steps = 12
    sampler = make_sampler(
        log_prob_fn=make_standard_normal_log_prob(dim),
        dim=dim,
        local_kernel=make_rwm_kernel(scale=0.1),
        global_proposal=None,
        p_global=0.0,
    )

    # Act
    chain, stats = sampler.run(initial_x=torch.zeros(dim), num_steps=steps, warmup=0, seed=321, progress=False)

    # Assert
    assert chain.shape == (steps, dim)
    # Stats should be a dict with unique keys by construction; still validate for debugability.
    assert_unique(list(stats.keys()), context="stats keys")

