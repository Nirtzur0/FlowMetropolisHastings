# Repository Audit Checklist (2026-03-10, research-first paper validation)

Full report: [repo_audit.md](/Users/nirtzur/Documents/projects/FlowMH/docs/implementation/reports/repo_audit.md)  
Literature review: [20_literature_review.md](/Users/nirtzur/Documents/projects/FlowMH/docs/manifest/20_literature_review.md)  
Search and claim log: [20_literature_review_log.md](/Users/nirtzur/Documents/projects/FlowMH/docs/implementation/reports/20_literature_review_log.md)

## P0

- [x] Audit the paper-facing claims against code, tests, and reproduced benchmark evidence.
- [ ] Public messaging must stop implying that FlowMH is already validated for hard-target sampling benefit.
  - Evidence: current 4-mode and 16-mode reproduced runs show local-only MALA outperforming MFM on `MMD`, `KSD`, and wall-clock in this repo.
- [ ] Treat the current MFM implementation as a research scaffold, not a demonstrated state-of-the-art sampler.
  - Evidence: reduced Allen-Cahn and LGCP smoke runs also fail to show a benefit over local-only MALA.
- [ ] Keep paper provenance explicit: the repo implements an Eq.-18-style vector field and paper-inspired benchmark surface, but it is not yet a faithful reproduction of the published results.

## P1

- [x] Add internal paper benchmark targets and runner entrypoints for `mixture_4`, `mixture_16`, `allen_cahn`, and `lgcp_pines`.
- [x] Add math-contract coverage for non-trivial IMH/RWMH acceptance paths.
- [ ] Add a reproducible “paper-config” benchmark packet with GPU-capable settings, repeated seeds, and artifacted JSON outputs before restoring stronger performance claims.
- [ ] Decide whether the repo wants to chase paper reproduction or remain a small, contract-heavy research baseline.

## P2

- [ ] Extend benchmark reports with confidence intervals and multiple seeds once compute budget and release policy are defined.
- [ ] Consider exposing benchmark configs as versioned internal presets after the research verdict improves.

## Prompt-00 Handoff

- [x] Copy the claim-correction outcome into [02_milestones.md](/Users/nirtzur/Documents/projects/FlowMH/docs/implementation/checklists/02_milestones.md) as a research-validity packet.
- [x] Copy the literature review outputs into [00_status.md](/Users/nirtzur/Documents/projects/FlowMH/docs/implementation/00_status.md) and [03_worklog.md](/Users/nirtzur/Documents/projects/FlowMH/docs/implementation/03_worklog.md).
- [x] Keep the next packet bounded:
  - first: run repeated-seed benchmark evidence on the new runner
  - second: tune or simplify the MFM implementation against those benchmarks
  - defer: any broader marketing/adoption expansion until paper-facing evidence improves
