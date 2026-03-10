#!/usr/bin/env python3
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from flowmh import MFMConfig, run_mfm
from flowmh.targets.mixture import make_4_mode_mixture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal MFM sampler example on a built-in 4-mode Gaussian mixture target."
    )
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed.")
    parser.add_argument("--n-steps", type=int, default=30, help="Number of MFM steps.")
    parser.add_argument("--n-chains", type=int, default=32, help="Number of chains.")
    parser.add_argument(
        "--kq",
        type=int,
        default=9,
        help="Global-step cadence parameter (global step every kq+1 iterations).",
    )
    parser.add_argument(
        "--local-step-size", type=float, default=0.1, help="Step size for local MALA updates."
    )
    return parser.parse_args()


def _nanmean(values: jax.Array) -> float:
    arr = np.asarray(jax.device_get(values), dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return float("nan")
    return float(arr[finite].mean())


def main() -> int:
    args = parse_args()

    if args.n_steps < 1:
        raise ValueError("--n-steps must be >= 1")
    if args.n_chains < 1:
        raise ValueError("--n-chains must be >= 1")
    if args.kq < 0:
        raise ValueError("--kq must be >= 0")
    if args.local_step_size <= 0:
        raise ValueError("--local-step-size must be > 0")

    target = make_4_mode_mixture()
    cfg = MFMConfig(
        n_steps=args.n_steps,
        n_chains=args.n_chains,
        dim=target.dim,
        kq=args.kq,
        local_step_size=args.local_step_size,
        checkpoint_dir=None,
        checkpoint_every=0,
    )

    out = run_mfm(
        key=jax.random.PRNGKey(args.seed),
        target_log_prob=target.log_prob,
        cfg=cfg,
    )

    samples = np.asarray(jax.device_get(out.samples), dtype=float)
    sample_mean = samples.reshape(-1, samples.shape[-1]).mean(axis=0)

    print("FlowMH MFM mixture example completed.")
    print(f"samples shape: {samples.shape}")
    print(f"final beta: {float(jax.device_get(out.betas[-1])):.6f}")
    print(f"mean local accept rate: {_nanmean(out.local_accept_rate):.4f}")
    print(f"mean global accept rate: {_nanmean(out.global_accept_rate):.4f}")
    print(f"sample mean (flattened over steps/chains): {jnp.array(sample_mean)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
