from __future__ import annotations

import pytest
import torch

from diffmcmc.proposal.flow import FlowProposal
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def test_flowproposal_log_prob__deterministic_trace_true__is_deterministic_for_same_x() -> None:
    # Arrange
    seed_all(0)
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=True)
    x = torch.randn(7, 2)

    # Act
    lp1 = flow.log_prob(x)
    lp2 = flow.log_prob(x)

    # Assert
    assert torch.allclose(lp1, lp2)


def test_flowproposal_exactness_report__deterministic_trace_false__mentions_stochastic_log_q() -> None:
    # Arrange
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=False)

    # Act
    report = flow.exactness_report()

    # Assert
    assert any("deterministic_trace=False" in msg for msg in report)
    assert flow.is_exact() is False

