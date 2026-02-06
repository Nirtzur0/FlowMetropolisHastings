# DiffMCMC

> Give your sampler a wormhole drive. Keep Metropolis-Hastings as the flight controller.

**DiffMCMC** is a Bayesian inference library that pairs a learned **flow-matching** global proposal with an **(optionally) exact** Metropolis-Hastings correction. The result is a sampler that can **hop between modes** instead of politely vibrating inside one.

If you've ever watched HMC/NUTS do immaculate local exploration and then absolutely refuse to cross the energy desert, this is for you.

---

## What It Does (In One Diagram)

```mermaid
graph LR
    A[Current state x] -->|Local kernel| B[Local exploration]
    A -->|p_global| C{Global jump?}
    C -- Yes --> D[Flow proposal q_phi]
    D -->|ODE solve| E[Proposed x']
    E -->|MH / delayed-acceptance| F{Accept?}
    F -- Yes --> G[New state]
    F -- No --> A
```

- **Local kernel**: RWM, MALA (good at details, bad at long-distance relationships).
- **Global proposal**: a continuous normalizing flow (rectified flow / flow matching) that learns where probability mass lives.
- **Correction step**: MH (plus optional delayed-acceptance) to control bias.

For more detail, see `DESIGN.md`.

---

## Features (The Practical Ones)

- **Mixture-kernel MH**: local moves + occasional global "teleport" proposals.
- **Flow proposals**: `FlowProposal` with deterministic Hutchinson noise (for deterministic `log q(x)` when configured).
- **Inference modes**: explicit `exact | approx | pseudo_marginal` contracts with warnings and optional strictness.
- **Config-driven runner**: `diffmcmc-run --config ...` writes standardized artifacts for experiments.
- **Diagnostics**: ESS, rank-normalized R-hat (multi-chain).

---

## Quickstart

### Requirements

- Python 3.11+ (repo is currently running on Python 3.12)
- PyTorch 2.x

### Install (editable)

```bash
python3 -m pip install -e .
```

Dev tools:

```bash
python3 -m pip install -e ".[dev]"
```

### Try It (No API Reading Required)

```bash
python3 examples/demo_mog.py
diffmcmc-run --config configs/mog.toml
```

### Use as a Library (Minimal)

```python
import torch
from diffmcmc.core.kernels import RWMKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.proposal.flow import FlowProposal

def log_prob_fn(x: torch.Tensor) -> torch.Tensor:
    # Two 1D modes at -5 and +5 (written as a torch op to keep it differentiable-friendly)
    return torch.logsumexp(
        torch.stack([-0.5 * (x - 5) ** 2, -0.5 * (x + 5) ** 2]),
        dim=0,
    ).sum()

flow = FlowProposal(dim=2, deterministic_trace=True)

sampler = DiffusionMH(
    log_prob_fn=log_prob_fn,
    dim=2,
    local_kernel=RWMKernel(scale=1.0),
    global_proposal=flow,
    p_global=0.2,
    inference_mode="approx",   # start here; see "Inference Modes" below
    strict_exactness=False,
)

chain, stats = sampler.run(initial_x=torch.zeros(2), num_steps=2_000, warmup=200)
print(stats)
```

---

## A Tiny UI Tour (2 Examples)

### Example 1: The CLI Runner (progress bar + artifacts)

Run:

```bash
diffmcmc-run --config configs/mog.toml
```

What the "UI" looks like in practice (tqdm progress + your run folder filling up):

```text
Sampling: 100%|██████████| 60/60 [00:00<00:00, 75.66it/s]

runs/
  YYYYMMDD_HHMMSS_mog_demo/
    config.json
    stats.json
    chain.npy              # if num_chains=1
    chains.npy             # if num_chains>1
    diagnostics.json       # if num_chains>1 (R-hat summaries)
```

### Example 2: What You See When It Works (mode-jumping + a real inverse problem)

MoG trace showing cross-mode movement (toy, but brutally diagnostic):

![MoG Trace](paper/figures/mog_trace.png)

Photonic thin-film inversion (not a toy):

![Photonic Results](paper/figures/photonic_results.png)

See `examples/demo_mog.py` and `examples/run_photonic_inference.py`.

---

## Inference Modes (Read This Before You Claim “Exact”)

DiffMCMC treats inference mode as a *contract*.

| Mode | What you get | What you must provide | What can go wrong |
| --- | --- | --- | --- |
| `approx` | Fast sampling, best effort mixing | Nothing special | Biased if `log q` is approximate (by design). |
| `exact` | Delayed-acceptance MH using `log_prob_cheap` + `log_prob_exact` | A proposal that implements `log_prob_exact` (and ideally `log_prob_cheap`) | If exactness conditions are not met, DiffMCMC warns and can fall back to `approx` (or raise if `strict_exactness=True`). |
| `pseudo_marginal` | Correctness with stochastic proposal density estimates | `proposal.log_prob_unbiased` | `FlowProposal` does not implement this today, so it warns and falls back. |

Exactness notes for `FlowProposal`:
- `deterministic_trace=True` makes the Hutchinson noise a deterministic function of `x`.
- Integration grid consistency matters (step size divisibility is enforced/adjusted by default).
- High-dimensional "exact" density still uses estimators and may emit warnings via `proposal.exactness_report()`.

If you want the sampler to **refuse** to run in a non-conforming mode, set `strict_exactness=True`.

---

## Config-Driven Runs

You can drive experiments via TOML (see `configs/mog.toml`):

```bash
diffmcmc-run --config configs/mog.toml
```

The runner writes run artifacts (`config.json`, `stats.json`, and `.npy` chains) under `runs/` (or `--output-dir`).

CLI notes:
- Targets supported by the CLI today: `mog`, `banana`, `gaussian` (see `diffmcmc/cli.py`).
- Global proposal supported by the CLI today: `flow` (see `diffmcmc/cli.py`).

---

## Benchmarks, Tests, and Internals

- Benchmarks report: `benchmarks/REPORT.md`
- Run benchmarks: `python3 benchmarks/run_benchmarks.py`
- Run tests: `scripts/test.sh` (or `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest`)
- Design notes: `DESIGN.md`

---

## Contributing

PRs welcome. Keep it simple:

1. Add/adjust tests under `tests/`.
2. Include a short benchmark note if you change performance-critical code.

---

## License

MIT (see `pyproject.toml`).

---

Built with probability (and an unreasonable love of detailed balance).
