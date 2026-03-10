from __future__ import annotations

from dataclasses import dataclass

import jax
import pytest

from flowmh.diagnostics.ksd import ksd_imq_u_stat
from flowmh.diagnostics.mmd import mmd_rbf
from flowmh.sampler.mfm_sampler import run_mfm
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]

MMD_RUN_MAX = 0.25
KSD_RUN_MAX = 0.50
MMD_SHIFT_GAP_MIN = 0.25
KSD_SHIFT_GAP_MIN = 5.00
BETA_FINAL_MIN = 0.99


@dataclass(frozen=True)
class DiagnosticSnapshot:
    mmd_run: float
    mmd_shifted: float
    ksd_run: float
    ksd_shifted: float
    beta_final: float


def _run_diagnostic_snapshot(*, seed: int) -> DiagnosticSnapshot:
    dim = 2
    log_prob = make_gaussian_log_prob_single(dim=dim)
    cfg = make_mfm_cfg(
        n_steps=12,
        n_chains=8,
        dim=dim,
        kq=2,
        local_step_size=0.1,
        enable_tempering=True,
        checkpoint_dir=None,
        checkpoint_every=0,
    )
    out = run_mfm(key=jax.random.PRNGKey(seed), target_log_prob=log_prob, cfg=cfg)
    xs = out.samples[-4:].reshape((-1, dim))
    ref = jax.random.normal(jax.random.PRNGKey(seed + 100), shape=xs.shape)
    shifted = ref + 3.0

    return DiagnosticSnapshot(
        mmd_run=float(mmd_rbf(xs, ref, sigma2=1.0)),
        mmd_shifted=float(mmd_rbf(xs, shifted, sigma2=1.0)),
        ksd_run=float(ksd_imq_u_stat(xs, log_prob)),
        ksd_shifted=float(ksd_imq_u_stat(shifted, log_prob)),
        beta_final=float(out.betas[-1]),
    )


def test_mfm_outputs__seed0__meets_threshold_policy() -> None:
    """Release-facing diagnostics gate for the canonical seed/config pair."""
    metrics = _run_diagnostic_snapshot(seed=0)

    assert metrics.beta_final >= BETA_FINAL_MIN, metrics
    assert metrics.mmd_run <= MMD_RUN_MAX, metrics
    assert metrics.ksd_run <= KSD_RUN_MAX, metrics
    assert (metrics.mmd_shifted - metrics.mmd_run) >= MMD_SHIFT_GAP_MIN, metrics
    assert (metrics.ksd_shifted - metrics.ksd_run) >= KSD_SHIFT_GAP_MIN, metrics


def test_mfm_outputs__seed_set__stays_within_calibrated_threshold_envelope() -> None:
    """Calibration envelope to keep threshold constants evidence-backed and deterministic."""
    seeds = (0, 1, 2)
    snapshots = [_run_diagnostic_snapshot(seed=seed) for seed in seeds]

    max_mmd_run = max(s.mmd_run for s in snapshots)
    max_ksd_run = max(s.ksd_run for s in snapshots)
    min_mmd_gap = min((s.mmd_shifted - s.mmd_run) for s in snapshots)
    min_ksd_gap = min((s.ksd_shifted - s.ksd_run) for s in snapshots)
    min_beta_final = min(s.beta_final for s in snapshots)

    assert min_beta_final >= BETA_FINAL_MIN, snapshots
    assert max_mmd_run <= MMD_RUN_MAX, snapshots
    assert max_ksd_run <= KSD_RUN_MAX, snapshots
    assert min_mmd_gap >= MMD_SHIFT_GAP_MIN, snapshots
    assert min_ksd_gap >= KSD_SHIFT_GAP_MIN, snapshots
