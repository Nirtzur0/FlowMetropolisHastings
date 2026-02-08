import pytest

from tests.helpers.assertions import assert_allowed_values

pytestmark = pytest.mark.unit


def test_global_kernel_kind__allowed_values() -> None:
    assert_allowed_values(
        ["rwmh", "imh"], allowed={"rwmh", "imh"}, context="unit:global_kernel_kind"
    )


def test_global_kernel_kind__unexpected_value_fails() -> None:
    with pytest.raises(AssertionError, match=r"unexpected values"):
        assert_allowed_values(
            ["rwmh", "nope"], allowed={"rwmh", "imh"}, context="unit:global_kernel_kind"
        )
