# Research Audit Report

Date: 2026-03-10

## Verdict

**Engineering quality: strong. Research validity: partial. Public benefit claim: not yet earned.**

FlowMH is a credible research library scaffold: the codebase is typed, tested, reproducible under fixed seeds, and its core sampler math is largely internally consistent. The failure is on the scientific-claim layer. The repository currently overstates its evidence for "robust MCMC on hard targets" and for flow-informed global benefit. The reproduced benchmark evidence in this repo does not support those claims yet.

## Claim Matrix

| Claim | Repo evidence | Paper evidence | Audit verdict | Notes |
| --- | --- | --- | --- | --- |
| Batched MALA is implemented correctly and reproducibly. | Strong | Standard background | `repo-supported` | Gaussian moment tests and manual MH checks are solid. |
| CNF forward/inverse log-det mechanics are mathematically consistent. | Strong | Strong | `repo-supported` | Closed-form CNF tests and new acceptance-decision tests support this. |
| Global IMH/RWMH acceptance ratios are correct. | Strong | Strong | `repo-supported` | New unit tests reconstruct the accept/reject decision manually. |
| ESS-based tempering update is monotone and targets the requested band. | Strong | Strong | `repo-supported` | Existing unit tests are appropriate for the heuristic actually implemented. |
| The vector-field architecture matches the published MFM parameterization. | Partial | Strong | `paper-supported only` | The repo is Eq.-18-style, not Eq.-18-equivalent: it lacks the paper's scalar reweight head and makes other simplifications. |
| The library currently demonstrates improved multimodal sampling over local-only MALA. | Weak | Claimed by paper | `contradicted` | Reproduced 4-mode, 16-mode, Allen-Cahn, and LGCP audit runs do not show a benefit in this repo. |
| The library currently demonstrates comparable quality at lower cost. | Weak | Claimed by paper | `contradicted` | The current repo runs were worse than MALA and substantially slower. |
| The library is testable and reproducible as a research baseline. | Strong | N/A | `repo-supported` | Full suite passes; benchmark runner and paper targets are now internalized. |

## Math and Code Fidelity

### What matches well

- `mala_step` uses the standard overdamped Langevin proposal with the expected log-space MH correction.
- `cnf_forward_and_logdet` and `cnf_inverse_and_logdet` match the continuous change-of-variables identities used by neural ODE / CNF papers.
- `global_flow_step` computes the IMH and RWMH acceptance ratios in the correct reference-space form.
- The flow-matching loss uses the optimal-transport conditional path shape from the Flow Matching paper.

### Important deviations from the paper

- The current vector field in [vector_field_net.py](/Users/nirtzur/Documents/projects/FlowMH/flowmh/flow/vector_field_net.py) is only "Eq. 18 style." The paper writes `NN*(t) v_theta(x) = NN(x,t) + NN(t) * grad log pi(x)`, while the repo implements `nn_xt + nn_t * grad log pi_beta(x)` with zero-initialized heads and no explicit scalar reweight output. That is a meaningful architectural deviation, not just a naming difference.
- The repo defaults are far from the paper's experimental settings:
  - much smaller chain counts for examples and smoke runs,
  - much smaller flow / CNF settings,
  - different execution budget,
  - CPU-first local runs instead of the paper's V100 GPU environment.
- The current release diagnostics (`tests/integration/diagnostics/test_paper_parity_metrics.py`) validate toy correctness signals, not paper-level performance claims.

### Interpretation

The repo does not appear to contain an obvious sign bug in the MALA/CNF/global-MH math. The more likely reason for the research gap is implementation drift from the published method plus much weaker benchmark settings and tuning.

## Empirical Reproduction Ladder

Commands run:

```bash
python3 scripts/run_paper_benchmarks.py --benchmark mixture_4 --n-steps 128 --n-chains 128 --kq 99 --local-step-size 0.2 --trace-estimator exact
python3 scripts/run_paper_benchmarks.py --benchmark mixture_16 --n-steps 128 --n-chains 128 --kq 99 --local-step-size 0.2 --trace-estimator exact
python3 scripts/run_paper_benchmarks.py --benchmark allen_cahn --n-steps 32 --n-chains 64 --kq 9 --local-step-size 0.0001
python3 scripts/run_paper_benchmarks.py --benchmark lgcp_pines --n-steps 8 --n-chains 4 --kq 3 --local-step-size 0.01
```

### Audit results

| Benchmark | Sampler | Key evidence | Verdict |
| --- | --- | --- | --- |
| 4-mode mixture | `mala` | `MMD=0.00193`, `KSD=0.00128`, `1.04s` | Strong local baseline |
| 4-mode mixture | `mfm` | `MMD=0.35845`, `KSD=9.8425`, global accept `0.0`, `19.41s` | Fails the benefit claim |
| 16-mode mixture | `mala` | `MMD=0.03227`, `KSD=0.00114`, `16/16` modes, `1.10s` | Strong local baseline |
| 16-mode mixture | `mfm` | `MMD=0.32748`, `KSD=14.7981`, `6/16` modes, `18.34s` | Fails the benefit claim |
| Allen-Cahn (reduced CPU audit config) | `mala` | `KSD=4213.6`, `mean_log_prob=-606.7`, `0.78s` | Baseline only |
| Allen-Cahn (reduced CPU audit config) | `mfm` | `KSD=32485.6`, `final_beta=0.0148`, `13.23s` | Worse than baseline |
| LGCP pines (smoke config) | `mala` | `KSD=56.26`, `mean_log_prob=-2122.1`, `0.65s` | Baseline only |
| LGCP pines (smoke config) | `mfm` | `KSD=87.97`, `final_beta=0.00355`, `8.02s` | Worse than baseline |

### Scope caveat

The Allen-Cahn and LGCP runs above are intentionally reduced CPU audit configs, not full paper reproductions. They are still useful because they show the same pattern as the more paper-like 4-mode and 16-mode runs: the current repo defaults and architecture do not currently produce a convincing empirical win for MFM.

## Is This Library Helpful and Impressive?

### Helpful today

- Yes, as a small research codebase for:
  - studying MALA + CNF + MH correction mechanics,
  - testing checkpoint/artifact contracts,
  - running controlled toy experiments,
  - iterating on paper-inspired benchmark infrastructure.

### Impressive today

- Not as a sampler-performance artifact.
- The impressive part is the engineering discipline around a research sampler, not the current research result.

### User-facing consequence

The README and related public docs should describe FlowMH as an experimental, benchmark-in-progress MFM library whose current strengths are correctness scaffolding and reproducibility, not demonstrated hard-target performance.

## Prioritized Outcomes

### P0

- Narrow all public benefit claims to the evidence the repo actually has.
- Stop equating the current implementation with the paper result.
- Treat benchmark regressions against local-only MALA as the primary research issue.

### P1

- Run repeated-seed benchmark packets on the new benchmark runner and artifact the JSON outputs.
- Add one "paper-config" benchmark preset per target before reintroducing any stronger performance language.
- Audit the vector-field architecture and training schedule against the authors' reference repo.

### P2

- Decide whether to pursue faithful reproduction or remain a small educational/research baseline.
- If reproduction remains the goal, encode GPU-oriented benchmark workflows outside CI and keep CI to smoke-level benchmark validity.
