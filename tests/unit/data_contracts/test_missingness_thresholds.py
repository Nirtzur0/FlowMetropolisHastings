import numpy as np
import pytest

from tests.helpers.assertions import assert_missing_rate

pytestmark = pytest.mark.unit


def test_missing_rate__finite_values__passes() -> None:
    xs = np.array([0.0, 1.0, -3.0, 4.5])
    assert_missing_rate(xs, max_rate=0.0, context="unit:finite")


def test_missing_rate__nan_or_inf__fails_with_debug_context() -> None:
    xs = np.array([0.0, np.nan, np.inf, 1.0])
    with pytest.raises(AssertionError, match=r"missing_rate=.*exceeds max_rate=.*sample_bad="):
        assert_missing_rate(xs, max_rate=0.25, context="unit:missingness")
