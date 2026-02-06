from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.helpers.assertions import assert_missing_rate
from tests.helpers.factories import make_sampler, make_rwm_kernel, make_standard_normal_log_prob, make_flowproposal
from tests.helpers.fakes import ZeroVelocity


pytestmark = pytest.mark.unit


def test_chain_output__happy_path__has_zero_nan_or_inf() -> None:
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
    chain, _ = sampler.run(initial_x=torch.zeros(dim), num_steps=20, warmup=0, seed=123, progress=False)

    # Assert
    assert_missing_rate(chain, max_rate=0.0, context="DiffusionMH.run chain")


def test_flowproposal_log_prob_outputs__happy_path__finite() -> None:
    # Arrange
    dim = 3
    flow = make_flowproposal(dim, model=ZeroVelocity(), deterministic_trace=True, step_size=0.1)
    x = torch.randn(12, dim)

    # Act
    lq = flow.log_prob(x)
    lq_cheap = flow.log_prob_cheap(x)
    lq_exact = flow.log_prob_exact(x)

    # Assert
    assert_missing_rate(lq.detach().cpu().numpy(), max_rate=0.0, context="FlowProposal.log_prob")
    assert_missing_rate(lq_cheap.detach().cpu().numpy(), max_rate=0.0, context="FlowProposal.log_prob_cheap")
    assert_missing_rate(lq_exact.detach().cpu().numpy(), max_rate=0.0, context="FlowProposal.log_prob_exact")

