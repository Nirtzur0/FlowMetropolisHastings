import numpy as np
import pytest

from tests.helpers.assertions import assert_in_range

pytestmark = pytest.mark.unit


def test_in_range__accept_rate__within_0_1() -> None:
    accept = np.array([0.0, 0.5, 1.0])
    assert_in_range(accept, min=0.0, max=1.0, context="unit:accept_rate")


def test_in_range__accept_rate__out_of_bounds_fails() -> None:
    accept = np.array([-0.1, 0.2, 1.1])
    with pytest.raises(AssertionError, match=r"expected >="):
        assert_in_range(accept, min=0.0, max=1.0, context="unit:accept_rate")


def test_in_range__betas__within_0_1() -> None:
    betas = np.array([0.0, 0.25, 1.0])
    assert_in_range(betas, min=0.0, max=1.0, context="unit:betas")
