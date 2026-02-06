from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def _ctx(context: str | None) -> str:
    return "" if not context else f" [{context}]"


def assert_required_fields(obj: Mapping[str, Any], fields: Sequence[str], *, context: str | None = None) -> None:
    missing = [f for f in fields if f not in obj]
    assert not missing, f"Missing required fields: {missing}.{_ctx(context)}"


def assert_missing_rate(values: Any, *, max_rate: float, context: str | None = None) -> None:
    """
    Missing means NaN or +/-Inf.
    Works for numpy arrays and array-like sequences.
    """
    arr = np.asarray(values)
    if arr.size == 0:
        return
    bad = ~np.isfinite(arr)
    rate = float(np.mean(bad))
    if rate > max_rate:
        idx = np.argwhere(bad)
        sample = idx[:5].tolist()
        raise AssertionError(
            f"Missing/non-finite rate {rate:.6f} exceeds max_rate={max_rate}. "
            f"bad_count={int(bad.sum())}/{arr.size}, sample_bad_indices={sample}.{_ctx(context)}"
        )


def assert_in_range(
    values: Any,
    *,
    min: float | None = None,
    max: float | None = None,
    allow_nan: bool = False,
    context: str | None = None,
) -> None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return
    if not allow_nan and not np.isfinite(arr).all():
        bad = np.argwhere(~np.isfinite(arr))[:5].tolist()
        raise AssertionError(f"Found non-finite values at indices={bad}.{_ctx(context)}")

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return

    obs_min = float(np.min(finite))
    obs_max = float(np.max(finite))
    if min is not None and obs_min < min:
        raise AssertionError(
            f"Observed min={obs_min} is below expected min={min}. obs_max={obs_max}.{_ctx(context)}"
        )
    if max is not None and obs_max > max:
        raise AssertionError(
            f"Observed max={obs_max} is above expected max={max}. obs_min={obs_min}.{_ctx(context)}"
        )


def assert_allowed_values(values: Iterable[Any], allowed: set[Any], *, context: str | None = None) -> None:
    values_list = list(values)
    unexpected = [v for v in values_list if v not in allowed]
    if unexpected:
        counts = Counter(unexpected)
        raise AssertionError(f"Unexpected values: {dict(counts)}; allowed={sorted(allowed)}.{_ctx(context)}")


def assert_unique(values: Iterable[Any], *, context: str | None = None) -> None:
    values_list = list(values)
    counts = Counter(values_list)
    dups = {k: v for k, v in counts.items() if v > 1}
    assert not dups, f"Duplicate values found: {dups}.{_ctx(context)}"


def assert_probability_vector(vec: Sequence[float], *, tol: float = 1e-6, context: str | None = None) -> None:
    arr = np.asarray(vec, dtype=float)
    assert_in_range(arr, min=0.0 - tol, max=1.0 + tol, context=context)

