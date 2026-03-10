#!/usr/bin/env python3
from __future__ import annotations

import argparse

from flowmh.diagnostics.paper_benchmarks import (
    SamplerName,
    run_benchmark,
    write_runs_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run internal paper-derived benchmark comparisons for FlowMH."
    )
    parser.add_argument(
        "--benchmark",
        choices=["mixture_4", "mixture_16", "allen_cahn", "lgcp_pines"],
        required=True,
        help="Benchmark target to evaluate.",
    )
    parser.add_argument(
        "--sampler",
        choices=["mala", "mfm", "both"],
        default="both",
        help="Sampler to run.",
    )
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed.")
    parser.add_argument("--n-steps", type=int, default=64, help="Number of sampling steps.")
    parser.add_argument("--n-chains", type=int, default=32, help="Number of parallel chains.")
    parser.add_argument("--burn-frac", type=float, default=0.5, help="Burn-in fraction.")
    parser.add_argument("--local-step-size", type=float, default=0.1, help="MALA step size.")
    parser.add_argument(
        "--kq",
        type=int,
        default=9,
        help="Number of local steps between global MFM steps.",
    )
    parser.add_argument(
        "--disable-tempering",
        action="store_true",
        help="Disable adaptive tempering for the MFM run.",
    )
    parser.add_argument(
        "--ess-frac",
        type=float,
        default=0.95,
        help="ESS fraction target when tempering is enabled.",
    )
    parser.add_argument(
        "--global-kernel-kind",
        choices=["rwmh", "imh"],
        default="rwmh",
        help="Global proposal family for MFM.",
    )
    parser.add_argument(
        "--flow-hidden-width",
        type=int,
        default=128,
        help="Hidden width for each MFM flow-network tower.",
    )
    parser.add_argument(
        "--fourier-dim",
        type=int,
        default=128,
        help="Fourier feature count for the MFM time embedding.",
    )
    parser.add_argument(
        "--trace-estimator",
        choices=["hutchinson", "exact"],
        default="hutchinson",
        help="Trace estimator for CNF Jacobian divergence.",
    )
    parser.add_argument(
        "--hutchinson-samples",
        type=int,
        default=1,
        help="Number of Hutchinson samples when using the stochastic trace estimator.",
    )
    parser.add_argument(
        "--num-time-steps",
        type=int,
        default=2,
        help="CNF ODE integration grid size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Flow training learning rate for MFM.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Flow training weight decay for MFM.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to write the collected run summaries as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark = args.benchmark

    samplers: list[SamplerName]
    if args.sampler == "both":
        samplers = ["mala", "mfm"]
    else:
        samplers = [args.sampler]

    runs = []
    for sampler in samplers:
        run = run_benchmark(
            benchmark=benchmark,  # type: ignore[arg-type]
            sampler=sampler,
            seed=args.seed,
            n_steps=args.n_steps,
            n_chains=args.n_chains,
            burn_frac=args.burn_frac,
            local_step_size=args.local_step_size,
            kq=args.kq,
            enable_tempering=not args.disable_tempering,
            ess_frac=args.ess_frac,
            global_kernel_kind=args.global_kernel_kind,
            flow_hidden_width=args.flow_hidden_width,
            fourier_dim=args.fourier_dim,
            trace_estimator=args.trace_estimator,
            hutchinson_samples=args.hutchinson_samples,
            num_time_steps=args.num_time_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        runs.append(run)
        print(run.to_json())

    if args.output_json:
        write_runs_json(args.output_json, runs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
