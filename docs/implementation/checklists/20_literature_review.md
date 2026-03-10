# Literature Review Checklist

- [x] Infer the audit question from repo claims and benchmark scope.
  - AC: review is scoped to claim validation for FlowMH as an MFM implementation.
  - Verify: manual review of `README.md`, `docs/manifest/00_overview.md`, and the NeurIPS 2024 paper.
  - Files: `docs/manifest/20_literature_review.md`, `docs/implementation/reports/20_literature_review_log.md`
  - Docs: same
  - Alternatives: N/A

- [x] Ground at least 10 load-bearing sources in `docs/artifacts/index.json`.
  - AC: benchmark, algorithm, and diagnostic claims have artifact IDs.
  - Verify: manual review of `docs/artifacts/index.json`.
  - Files: `docs/artifacts/index.json`
  - Docs: `docs/manifest/20_literature_review.md`, `docs/implementation/reports/20_literature_review_log.md`
  - Alternatives: keep only the paper artifact (rejected: insufficient for claim audit)

- [x] Distinguish repo-supported claims from paper-only claims.
  - AC: the literature review and repo audit both include an explicit claim matrix.
  - Verify: manual review of `docs/manifest/20_literature_review.md` and `docs/implementation/reports/repo_audit.md`.
  - Files: `docs/manifest/20_literature_review.md`, `docs/implementation/reports/repo_audit.md`
  - Docs: same
  - Alternatives: docs-only narrative without explicit claim statuses (rejected: too easy to overclaim)

- [x] Tie the literature review back to executable benchmark evidence.
  - AC: the review references internal benchmark commands and does not rely on citations alone.
  - Verify: `python3 scripts/run_paper_benchmarks.py --benchmark mixture_4 --n-steps 128 --n-chains 128 --kq 99 --local-step-size 0.2 --trace-estimator exact`
  - Files: `scripts/run_paper_benchmarks.py`, `flowmh/diagnostics/paper_benchmarks.py`
  - Docs: `docs/implementation/reports/repo_audit.md`
  - Alternatives: literature-only audit (rejected: insufficient for repo claim validation)
