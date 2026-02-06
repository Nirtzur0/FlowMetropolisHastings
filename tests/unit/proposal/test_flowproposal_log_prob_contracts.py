from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from diffmcmc.proposal.flow import FlowProposal
from tests.helpers.fakes import ZeroVelocity, LinearVelocity
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def _standard_normal_log_prob(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        x = x.unsqueeze(0)
    d = x.shape[1]
    return -0.5 * torch.sum(x**2, dim=1) - 0.5 * d * math.log(2.0 * math.pi)


def test_flowproposal_log_prob__batch_input__returns_finite_vector() -> None:
    # Arrange
    seed_all(0)
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=True)
    x = torch.randn(10, 2)

    # Act
    lp = flow.log_prob(x)

    # Assert
    assert lp.shape == (10,)
    assert torch.isfinite(lp).all()


def test_flowproposal_log_prob__zero_velocity__matches_standard_normal_density() -> None:
    # Arrange
    seed_all(0)
    flow = FlowProposal(dim=3, model=ZeroVelocity(), step_size=0.1, deterministic_trace=True, integrator="rk4")
    x = torch.randn(8, 3)

    # Act
    lp = flow.log_prob(x)

    # Assert
    expected = _standard_normal_log_prob(x)
    assert torch.allclose(lp, expected, atol=1e-5)


def test_flowproposal_log_prob_exact__linear_velocity__matches_continuity_equation_sign_convention() -> None:
    """
    For v(x)=a x, div(v)=a D (constant). The continuous-time density at t=1 is:
      z = x * exp(-a)
      log q(x) = log p(z) - a D
    This test is intentionally small and deterministic to catch sign errors.
    """
    # Arrange
    seed_all(0)
    a = 0.5
    dim = 2
    flow = FlowProposal(
        dim=dim,
        model=LinearVelocity(a),
        step_size=0.05,
        integrator="euler",
        deterministic_trace=True,
        exact_discrete_logdet=False,  # ensure we exercise divergence-integral path
        max_exact_trace_dim=64,
    )
    x = torch.tensor([[0.2, -0.3], [1.0, 2.0]], dtype=torch.float32)

    # Act
    lp = flow.log_prob_exact(x)

    # Assert
    z = x * float(np.exp(-a))
    expected = _standard_normal_log_prob(z) - (a * dim)
    assert torch.allclose(lp, expected, atol=5e-2), (lp, expected)


@pytest.mark.parametrize("integrator", ["rk4", "euler"])
def test_flowproposal_log_prob_cheap_and_exact__both_integrators__return_finite(integrator: str) -> None:
    # Arrange
    seed_all(0)
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=True, integrator=integrator)
    x = torch.randn(6, 2)

    # Act
    lq_cheap = flow.log_prob_cheap(x)
    lq_exact = flow.log_prob_exact(x)

    # Assert
    assert lq_cheap.shape == (6,)
    assert lq_exact.shape == (6,)
    assert torch.isfinite(lq_cheap).all()
    assert torch.isfinite(lq_exact).all()


def test_flowproposal_step_size__not_divisible__warns_and_adjusts() -> None:
    # Arrange / Act
    with pytest.warns(RuntimeWarning, match="does not divide 1.0"):
        flow = FlowProposal(dim=2, step_size=0.3, deterministic_trace=True, enforce_divisible=True, auto_adjust_step_size=True)

    # Assert
    assert abs(flow.step_size * flow.num_steps - 1.0) < 1e-6


def test_flowproposal_mixture_density__mixture_prob_positive__returns_finite() -> None:
    # Arrange
    seed_all(0)
    flow = FlowProposal(dim=2, step_size=0.1, deterministic_trace=True, mixture_prob=0.2, broad_scale=3.0)
    x = torch.randn(9, 2)

    # Act
    lp = flow.log_prob_exact(x)

    # Assert
    assert lp.shape == (9,)
    assert torch.isfinite(lp).all()

