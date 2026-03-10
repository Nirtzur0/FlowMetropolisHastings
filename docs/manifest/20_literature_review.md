# Literature Review and Claim Validation

## 1. Problem statement

FlowMH claims to be a JAX-first implementation of Markovian Flow Matching that mixes local MCMC, flow-informed global proposals, and ESS-based tempering for hard unnormalized targets. The literature review question is therefore not just "is the math recognizable," but "which claims are actually justified by the current repo versus only by the paper?"

This review treats FlowMH as a separate implementation. The NeurIPS 2024 paper is the reference algorithm artifact, but the repo must earn its own claims through source-grounded math fidelity and executable benchmark evidence.

## 2. Scope and regimes

- Primary regime: finite-dimensional differentiable targets with vector-valued states.
- Repo-implemented benchmark ladder: 4-mode mixture, 16-mode mixture, 1D Allen-Cahn field, LGCP pines.
- Audit environment: CPU-first local runs, with reduced benchmark budgets for high-dimensional problems.
- Out of scope for this pass: competitor re-implementation, non-asymptotic theory proofs, GPU throughput optimization.

## 3. Canonical references

- `art-001`: Cabezas, Sharrock, Nemeth (2024). MFM paper. Core algorithm and benchmark claims.
- `art-005`: `albcab/mfm` reference repo. Exact benchmark definitions and hyperparameter surface.
- `art-007`: Lipman et al. Flow Matching for Generative Modeling. Defines the conditional flow matching objective and OT path.
- `art-008`: Chen et al. Neural ODEs. Foundation for continuous-time flow dynamics.
- `art-009`: Grathwohl et al. FFJORD. Foundation for CNF likelihood and Hutchinson-trace practice.
- `art-010`: Roberts and Tweedie (1996). Classical MALA/Langevin reference.
- `art-011`: Liu, Lee, Jordan (2016) / NeurIPS 2015 proceedings version. KSD diagnostic basis.
- `art-012`: Gretton et al. (2012). MMD diagnostic basis.
- `art-013`: Hoffman et al. NeuTra HMC. Reference neural-transport MCMC baseline family.
- `art-014`: Møller et al. (1998). LGCP benchmark parameterization.
- `art-015`: Berglund, Di Gesù, Weber (2017). Allen-Cahn benchmark-domain source.

## 4. Key claims

| Claim | Source | Assumptions | Evidence | Confidence | Implications |
| --- | --- | --- | --- | --- | --- |
| The repo's MALA proposal and MH correction are mathematically standard. | `art-010` | differentiable log density, finite step size | code audit + unit tests | High | Keep as a supported claim. |
| CNF forward/inverse log-det handling matches continuous change-of-variables theory. | `art-008`, `art-009` | ODE solver error is controlled | code audit + closed-form tests | High | Keep as a supported claim. |
| The flow-matching loss path is derived from the OT conditional path in Flow Matching. | `art-007` | OT conditional path, small `sigma_min` | code audit | High | Keep as a supported claim. |
| The current vector field is the paper's Eq. 18 architecture. | `art-001`, `art-005` | exact architectural fidelity matters | code audit | Medium | Narrow: call it Eq.-18-style, not identical. |
| ESS tempering can help mode discovery in multimodal targets. | `art-001` | enough chain diversity, suitable runtime budget | repo tests + paper claim | Medium | Keep only as a hypothesis for this repo, not a demonstrated result. |
| Current FlowMH demonstrates improved hard-target sampling over local-only MALA. | `art-001` | faithful reproduction or equivalent implementation | benchmark runner outputs | High | Remove or downgrade; current repo evidence contradicts it. |
| Current FlowMH demonstrates comparable quality at lower cost. | `art-001` | comparable configs and implementation fidelity | benchmark runner outputs | High | Remove or downgrade; current repo evidence contradicts it. |
| FlowMH is a helpful research baseline because it is testable and reproducible. | repo + `art-001` | benchmark truth is clearly separated from paper claims | test suite + checkpoint/artifact contracts | High | Keep as the main public value proposition. |

## 5. Competing viewpoints and contradictions

- The MFM paper explicitly reports that performance depends heavily on benchmark, hyperparameter choice, and architecture. The repo's current benchmark results agree with that limitation, not with a strong universal benefit claim.
- The paper compares MFM to DDS, FAB, NF-MCMC, and AT-SMC. This repo currently only compares MFM to local-only MALA. That is enough to falsify overclaims about current repo benefit, but not enough to certify parity with the paper.
- The literature supports the diagnostics themselves (`KSD`, `MMD`), but diagnostics are only meaningful if the benchmark configuration is faithful. That is why the current audit treats reduced Allen-Cahn and LGCP runs as smoke evidence, not full reproductions.

## 6. What this means for this project

- Keep these claims:
  - the library implements MALA, CNF-based global MH steps, ESS tempering, and reproducible checkpoint/artifact workflows
  - the core sampler math is internally consistent
  - the repo is useful as a research scaffold
- Avoid these claims for now:
  - robust hard-target performance
  - impressive multimodal benefit
  - comparable-or-better performance at lower cost
- Required next step:
  - use the new paper benchmark runner to produce repeated-seed JSON evidence under more faithful benchmark configs before restoring stronger research claims

## 7. Proposed validation checklist

- Re-run 4-mode and 16-mode benchmarks with repeated seeds and artifact JSON output.
- Add one closer-to-paper configuration for Allen-Cahn and LGCP outside CI.
- Compare current vector-field architecture and optimizer schedule line-by-line against `art-005`.
- Keep public docs conservative until MFM beats or materially matches local-only MALA on at least one paper-derived benchmark in this repo.
