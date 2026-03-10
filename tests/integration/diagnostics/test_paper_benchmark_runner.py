from __future__ import annotations

import pytest

from flowmh.diagnostics.paper_benchmarks import run_benchmark

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_paper_benchmark_runner__mixture4__emits_comparative_metrics() -> None:
    mala = run_benchmark(
        benchmark="mixture_4",
        sampler="mala",
        seed=0,
        n_steps=24,
        n_chains=16,
        local_step_size=0.2,
    )
    mfm = run_benchmark(
        benchmark="mixture_4",
        sampler="mfm",
        seed=0,
        n_steps=24,
        n_chains=16,
        local_step_size=0.2,
        kq=9,
        trace_estimator="exact",
    )

    assert mala.mode_coverage_ratio is not None
    assert mfm.mode_coverage_ratio is not None
    assert 0.0 <= mala.mode_coverage_ratio <= 1.0
    assert 0.0 <= mfm.mode_coverage_ratio <= 1.0
    assert mala.mmd is not None and mala.mmd >= 0.0
    assert mfm.mmd is not None and mfm.mmd >= 0.0
    assert mfm.final_beta is not None
    assert mfm.mean_global_accept_rate is not None


def test_paper_benchmark_runner__allen_cahn__emits_bimodality_metrics() -> None:
    mala = run_benchmark(
        benchmark="allen_cahn",
        sampler="mala",
        seed=0,
        n_steps=16,
        n_chains=32,
        local_step_size=1e-4,
    )
    mfm = run_benchmark(
        benchmark="allen_cahn",
        sampler="mfm",
        seed=0,
        n_steps=16,
        n_chains=32,
        local_step_size=1e-4,
        kq=9,
    )

    assert mala.sign_coverage in (0, 1, 2)
    assert mfm.sign_coverage in (0, 1, 2)
    assert mala.mean_abs_magnetization is not None
    assert mfm.mean_abs_magnetization is not None
    assert mfm.final_beta is not None
