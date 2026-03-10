# Literature Review Log

## Scope

- Topic: claim validation for FlowMH as an implementation of Markovian Flow Matching.
- Active question cluster:
  - Which claims are supported by current repo evidence?
  - Which claims are only supported by the paper?
  - Which claims are contradicted by current benchmark results?
  - Which benchmark definitions can be reproduced faithfully from paper + reference repo sources?

## Search queries and sources used

- `"Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows"`
- `"Flow Matching for Generative Modeling" openreview`
- `"Neural Ordinary Differential Equations" arxiv 1806.07366`
- `"FFJORD" openreview`
- `"Exponential convergence of Langevin distributions and their discrete approximations"`
- `"A Kernel Two-Sample Test" JMLR`
- `"Measuring Sample Quality with Stein's Method"`
- `"NeuTra-lizing Bad Geometry in Hamiltonian Monte Carlo Using Neural Transport"`
- `"Log Gaussian Cox processes" doi`
- `"albcab/mfm" github`

## Included sources

| Artifact | Bibliographic details | Why included |
| --- | --- | --- |
| `art-001` | Cabezas, Sharrock, Nemeth, NeurIPS 2024 | Primary algorithm and benchmark claims |
| `art-005` | `albcab/mfm` GitHub repo | Exact benchmark definitions and hyperparameter surface |
| `art-006` | `finpines.csv` from reference repo | LGCP benchmark data |
| `art-007` | Lipman et al., Flow Matching for Generative Modeling, arXiv:2210.02747 | CFM objective and OT path |
| `art-008` | Chen et al., Neural ODEs, arXiv:1806.07366 | ODE parameterization foundation |
| `art-009` | Grathwohl et al., FFJORD, ICLR 2019 | CNF log-det / Hutchinson practice |
| `art-010` | Roberts and Tweedie, 1996, DOI `10.2307/3318418` | MALA/Langevin reference |
| `art-011` | Stein-method sample quality paper | KSD diagnostic basis |
| `art-012` | Gretton et al., JMLR 2012 | MMD diagnostic basis |
| `art-013` | Hoffman et al., arXiv:1903.03704 | neural-transport MCMC baseline family |
| `art-014` | Møller et al., 1998, DOI `10.1111/1467-9469.00115` | LGCP benchmark parameterization |
| `art-015` | Berglund et al., 2017, DOI `10.1214/17-EJP54` | Allen-Cahn benchmark-domain source |

## Excluded sources

- Blog posts and secondary explainers on MCMC + flows.
  - Excluded because the paper + primary references were sufficient.
- External competitor repos beyond the MFM authors' repo.
  - Excluded because this audit did not re-implement competitor baselines.

## Per-source claim extraction notes

- `art-001`
  - Claims improved or comparable performance with lower computational cost on several synthetic and real examples.
  - Claims tempering is essential for discovering unknown modes in complex targets.
  - Claims only local convergence of flow parameters, not global optimality.
- `art-005`
  - Confirms exact benchmark names: `4-mode`, `gaussian-mixture`, `phi-four`, `pines`.
  - Confirms 16-mode mixture is randomly generated with seed `0`.
  - Confirms pines benchmark ships with a concrete `finpines.csv` dataset file.
- `art-007`
  - Justifies the OT conditional path used in FlowMH's flow loss.
  - Supports the repo's `sigma_min`-based conditional path construction.
- `art-008`, `art-009`
  - Support the continuous-time flow and log-determinant formulas used by the repo.
- `art-010`
  - Supports the basic MALA drift-plus-noise proposal and MH correction pattern.
- `art-011`, `art-012`
  - Support KSD and MMD as discrepancy diagnostics, but do not imply that passing a toy threshold proves hard-target benefit.
- `art-014`, `art-015`
  - Provide the benchmark-domain grounding for LGCP and Allen-Cahn.

## Artifact traceability map

| Source | Artifact ID | Usage in review | Notes |
| --- | --- | --- | --- |
| NeurIPS 2024 MFM paper PDF | `art-001` | claim matrix, benchmark expectations, mathematical audit | local PDF already tracked |
| Authors' reference repo | `art-005` | benchmark target definitions and hyperparameter audit | load-bearing code reference |
| `finpines.csv` | `art-006` | LGCP target implementation | vendored as repo data |
| Flow Matching paper | `art-007` | flow loss audit | metadata-only artifact |
| Neural ODE paper | `art-008` | CNF theory grounding | metadata-only artifact |
| FFJORD paper | `art-009` | CNF log-det + Hutchinson discussion | metadata-only artifact |
| MALA paper | `art-010` | MALA correctness audit | metadata-only artifact |
| KSD paper | `art-011` | benchmark diagnostics | metadata-only artifact |
| MMD paper | `art-012` | synthetic discrepancy diagnostics | metadata-only artifact |
| NeuTra paper | `art-013` | related-work positioning | metadata-only artifact |
| LGCP paper | `art-014` | benchmark parameter grounding | metadata-only artifact |
| Allen-Cahn paper | `art-015` | benchmark-domain grounding | metadata-only artifact |
