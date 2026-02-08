from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _to_numpy(x: Any) -> np.ndarray:
    # Keep helpers usable with both JAX and NumPy inputs without requiring JAX at import time.
    try:
        import jax  # type: ignore

        x = jax.device_get(x)
    except Exception:
        pass
    return np.asarray(x)


def assert_required_fields(obj: Any, fields: Sequence[str], *, context: str = "") -> None:
    prefix = f"{context}: " if context else ""

    if isinstance(obj, dict):
        missing = [f for f in fields if f not in obj]
        if missing:
            raise AssertionError(f"{prefix}missing required keys: {missing}")
        none_fields = [f for f in fields if obj.get(f) is None]
        if none_fields:
            raise AssertionError(f"{prefix}required keys are None: {none_fields}")
        return

    missing = [f for f in fields if not hasattr(obj, f)]
    if missing:
        raise AssertionError(f"{prefix}missing required fields: {missing}")

    none_fields = [f for f in fields if getattr(obj, f) is None]
    if none_fields:
        raise AssertionError(f"{prefix}required fields are None: {none_fields}")


def assert_missing_rate(
    values: Any, *, max_rate: float, context: str = "", sample: int = 5
) -> None:
    arr = _to_numpy(values).reshape((-1,))
    if arr.size == 0:
        prefix = f"{context}: " if context else ""
        raise AssertionError(f"{prefix}empty values; cannot compute missingness")

    missing_mask = ~np.isfinite(arr)
    missing = int(missing_mask.sum())
    rate = float(missing / arr.size)
    if rate > max_rate:
        prefix = f"{context}: " if context else ""
        bad = arr[missing_mask][:sample]
        raise AssertionError(
            f"{prefix}missing_rate={rate:.6f} exceeds max_rate={max_rate:.6f} "
            f"(missing={missing}/{arr.size}); sample_bad={bad.tolist()}"
        )


def assert_in_range(
    values: Any,
    *,
    min: float | None = None,
    max: float | None = None,
    allow_nan: bool = False,
    context: str = "",
    sample: int = 5,
) -> None:
    arr = _to_numpy(values).reshape((-1,))
    if arr.size == 0:
        prefix = f"{context}: " if context else ""
        raise AssertionError(f"{prefix}empty values; cannot check range")

    finite = np.isfinite(arr)
    if not allow_nan and not bool(finite.all()):
        prefix = f"{context}: " if context else ""
        bad = arr[~finite][:sample]
        raise AssertionError(f"{prefix}non-finite values found; sample_bad={bad.tolist()}")

    arr2 = arr[finite]
    if arr2.size == 0:
        if allow_nan:
            return
        prefix = f"{context}: " if context else ""
        raise AssertionError(f"{prefix}no finite values to check")

    obs_min = float(np.min(arr2))
    obs_max = float(np.max(arr2))

    if min is not None:
        bad_mask = arr2 < min
        if bool(bad_mask.any()):
            prefix = f"{context}: " if context else ""
            bad = arr2[bad_mask][:sample]
            raise AssertionError(
                f"{prefix}expected >= {min}, observed min={obs_min}, max={obs_max}; "
                f"sample_bad={bad.tolist()}"
            )

    if max is not None:
        bad_mask = arr2 > max
        if bool(bad_mask.any()):
            prefix = f"{context}: " if context else ""
            bad = arr2[bad_mask][:sample]
            raise AssertionError(
                f"{prefix}expected <= {max}, observed min={obs_min}, max={obs_max}; "
                f"sample_bad={bad.tolist()}"
            )


def assert_allowed_values(values: Any, allowed: Iterable[Any], *, context: str = "") -> None:
    allowed_set = set(allowed)
    arr = _to_numpy(values).reshape((-1,))
    unexpected: dict[Any, int] = {}
    for v in arr.tolist():
        if v not in allowed_set:
            unexpected[v] = unexpected.get(v, 0) + 1

    if unexpected:
        prefix = f"{context}: " if context else ""
        raise AssertionError(
            f"{prefix}unexpected values: {unexpected}; allowed={sorted(allowed_set)}"
        )


def assert_unique(values: Any, *, context: str = "", sample: int = 5) -> None:
    arr = _to_numpy(values).reshape((-1,))
    if arr.size == 0:
        return
    uniques, counts = np.unique(arr, return_counts=True)
    dupes = uniques[counts > 1]
    if dupes.size:
        prefix = f"{context}: " if context else ""
        raise AssertionError(
            f"{prefix}duplicate values found; sample_dupes={dupes[:sample].tolist()}"
        )


def assert_probability_vector(vec: Any, *, tol: float = 1e-6, context: str = "") -> None:
    arr = _to_numpy(vec).reshape((-1,))
    prefix = f"{context}: " if context else ""
    if arr.size == 0:
        raise AssertionError(f"{prefix}empty probability vector")
    if not bool(np.isfinite(arr).all()):
        raise AssertionError(f"{prefix}non-finite probabilities")
    if float(arr.min()) < -tol or float(arr.max()) > 1.0 + tol:
        raise AssertionError(f"{prefix}probabilities out of [0,1] (tol={tol})")
    s = float(arr.sum())
    if abs(s - 1.0) > tol:
        raise AssertionError(f"{prefix}probabilities do not sum to 1 (sum={s}, tol={tol})")
