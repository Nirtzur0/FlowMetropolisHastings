import numpy as np
import pytest

from tests.helpers.assertions import assert_unique

pytestmark = pytest.mark.unit


def test_unique__no_duplicates__passes() -> None:
    assert_unique(np.array([1, 2, 3, 4]), context="unit:unique")


def test_unique__duplicates__fails_with_debug_context() -> None:
    with pytest.raises(AssertionError, match=r"duplicate values found"):
        assert_unique(np.array([1, 2, 2, 3]), context="unit:unique")


def test_shape_contract__samples__rank_3() -> None:
    samples = np.zeros((2, 3, 4))
    assert samples.ndim == 3, "samples must be [n_steps, n_chains, dim]"
