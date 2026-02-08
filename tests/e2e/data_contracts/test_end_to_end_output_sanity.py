from pathlib import Path

import jax
import pytest

from flowmh.sampler.mfm_sampler import run_mfm
from tests.helpers.assertions import assert_in_range, assert_missing_rate, assert_required_fields
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.e2e, pytest.mark.slow]


def test_end_to_end_mfm_output__sane_ranges_and_missingness(tmp_path: Path) -> None:
    dim = 2
    n_chains = 4

    cfg = make_mfm_cfg(
        n_steps=3,
        n_chains=n_chains,
        dim=dim,
        kq=0,
        local_step_size=0.1,
        enable_tempering=True,
        checkpoint_dir=str(tmp_path / "ckpt"),
        checkpoint_every=0,
    )

    out = run_mfm(
        key=jax.random.PRNGKey(0),
        target_log_prob=make_gaussian_log_prob_single(dim=dim),
        cfg=cfg,
    )

    assert_required_fields(
        out,
        ["samples", "betas", "flow_losses", "local_accept_rate", "global_accept_rate"],
        context="e2e:MFMResult",
    )
    assert_missing_rate(out.samples, max_rate=0.0, context="e2e:samples")
    assert_missing_rate(out.flow_losses, max_rate=0.0, context="e2e:flow_losses")
    assert_in_range(out.betas, min=0.0, max=1.0, context="e2e:betas")
    assert_in_range(
        out.local_accept_rate, min=0.0, max=1.0, allow_nan=True, context="e2e:local_accept"
    )
    assert_in_range(
        out.global_accept_rate, min=0.0, max=1.0, allow_nan=True, context="e2e:global_accept"
    )
