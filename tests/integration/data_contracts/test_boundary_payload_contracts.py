from __future__ import annotations

from pathlib import Path

import jax
import pytest

from flowmh.checkpointing.pickle_ckpt import (
    MFM_CHECKPOINT_KIND,
    MFM_CHECKPOINT_SCHEMA_VERSION,
    load_pickle_checkpoint,
)
from flowmh.sampler.mfm_sampler import run_mfm
from tests.helpers.assertions import assert_required_fields
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_checkpoint_payload__required_keys_present(tmp_path: Path) -> None:
    dim = 2
    n_chains = 4
    n_steps = 2

    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=0,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(tmp_path / "ckpt"),
        checkpoint_every=1,
    )

    _ = run_mfm(
        key=jax.random.PRNGKey(0),
        target_log_prob=make_gaussian_log_prob_single(dim=dim),
        cfg=cfg,
    )

    ckpt_path = tmp_path / "ckpt" / "mfm_step_000001.pkl"
    assert ckpt_path.exists()

    payload = load_pickle_checkpoint(ckpt_path)
    assert isinstance(payload, dict)

    assert_required_fields(
        payload, ["kind", "schema_version", "payload"], context="checkpoint envelope"
    )
    assert payload["kind"] == MFM_CHECKPOINT_KIND
    assert payload["schema_version"] == MFM_CHECKPOINT_SCHEMA_VERSION
    ckpt_payload = payload["payload"]
    assert isinstance(ckpt_payload, dict)

    assert_required_fields(
        ckpt_payload,
        [
            "step",
            "key",
            "beta",
            "chain_position",
            "chain_log_prob",
            "chain_grad_log_prob",
            "flow_params",
            "flow_opt_state",
            "flow_fourier_random",
        ],
        context="checkpoint payload",
    )
