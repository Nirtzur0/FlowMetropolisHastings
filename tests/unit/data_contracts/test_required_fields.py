import jax.numpy as jnp
import pytest

from flowmh.sampler.mala_sampler import MALAResult
from flowmh.sampler.mfm_sampler import MFMResult
from tests.helpers.assertions import assert_required_fields

pytestmark = pytest.mark.unit


def test_mala_result__required_fields_present_and_populated() -> None:
    out = MALAResult(samples=jnp.zeros((2, 3, 4)), acceptance_rate=jnp.array(0.5))
    assert_required_fields(out, ["samples", "acceptance_rate"], context="MALAResult")


def test_mfm_result__required_fields_present_and_populated() -> None:
    out = MFMResult(
        samples=jnp.zeros((2, 3, 4)),
        betas=jnp.zeros((2,)),
        flow_losses=jnp.zeros((2,)),
        local_accept_rate=jnp.zeros((2,)),
        global_accept_rate=jnp.zeros((2,)),
    )
    assert_required_fields(
        out,
        ["samples", "betas", "flow_losses", "local_accept_rate", "global_accept_rate"],
        context="MFMResult",
    )
