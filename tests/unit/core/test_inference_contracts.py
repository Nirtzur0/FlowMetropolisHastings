from __future__ import annotations

import pytest

from diffmcmc.core.inference import validate_inference_mode, InferenceMode


pytestmark = pytest.mark.unit


class _ApproxOnlyProposal:
    def log_prob(self, x):  # noqa: ANN001
        return x.sum() * 0.0


class _ExactProposal(_ApproxOnlyProposal):
    def log_prob_exact(self, x):  # noqa: ANN001
        return x.sum() * 0.0

    def log_prob_cheap(self, x):  # noqa: ANN001
        return x.sum() * 0.0


def test_validate_inference_mode__proposal_none_exact_requested__falls_back_to_approx_with_error() -> None:
    report = validate_inference_mode("exact", proposal=None, strict=False)
    assert report.requested_mode == InferenceMode.EXACT
    assert report.effective_mode == InferenceMode.APPROX
    assert report.errors


def test_validate_inference_mode__exact_requested_missing_log_prob_exact__falls_back_to_approx() -> None:
    report = validate_inference_mode("exact", proposal=_ApproxOnlyProposal(), strict=False)
    assert report.requested_mode == InferenceMode.EXACT
    assert report.effective_mode == InferenceMode.APPROX
    assert any("log_prob_exact" in e for e in report.errors)


def test_validate_inference_mode__exact_requested_strict_missing_log_prob_exact__raises() -> None:
    with pytest.raises(ValueError):
        validate_inference_mode("exact", proposal=_ApproxOnlyProposal(), strict=True)


def test_validate_inference_mode__exact_requested_with_contract_methods__stays_exact() -> None:
    report = validate_inference_mode("exact", proposal=_ExactProposal(), strict=True)
    assert report.effective_mode == InferenceMode.EXACT


def test_validate_inference_mode__pseudo_marginal_missing_unbiased__downgrades_to_approx() -> None:
    report = validate_inference_mode("pseudo_marginal", proposal=_ExactProposal(), strict=False)
    assert report.requested_mode == InferenceMode.PSEUDO_MARGINAL
    assert report.effective_mode == InferenceMode.APPROX
    assert report.warnings

