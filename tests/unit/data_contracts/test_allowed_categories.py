from __future__ import annotations

import pytest

from diffmcmc.core.inference import validate_inference_mode
from diffmcmc.proposal.flow import FlowProposal
from tests.helpers.assertions import assert_allowed_values


pytestmark = pytest.mark.unit


def test_inference_mode__allowed_strings__are_accepted() -> None:
    # Arrange
    proposal = FlowProposal(dim=2, deterministic_trace=True)
    modes = ["approx", "exact", "pseudo_marginal"]

    # Act
    reports = [validate_inference_mode(m, proposal=proposal, strict=False) for m in modes]

    # Assert
    assert_allowed_values([r.requested_mode.value for r in reports], allowed=set(modes), context="requested modes")


def test_inference_mode__invalid_string__raises_value_error() -> None:
    with pytest.raises(ValueError):
        validate_inference_mode("not-a-mode", proposal=FlowProposal(dim=2), strict=False)


def test_flowproposal_integrator__allowed_values__constructs() -> None:
    assert_allowed_values(["rk4", "euler"], allowed={"rk4", "euler"}, context="integrator")
    FlowProposal(dim=2, integrator="rk4")
    FlowProposal(dim=2, integrator="euler")

