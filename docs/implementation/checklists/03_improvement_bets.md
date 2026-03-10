# Checklist: Improvement Bets (Prompt-14)

Date: 2026-02-09 (post Prompt-03 B26 alignment confirmation; post-B26 improvement-direction reroute)

## Selected Direction Bets

- [x] B27 Outcome: checkpoint resume validates `step` payload type/shape and rejects invalid values.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: non-integer/negative/non-scalar checkpoint step values fail fast with explicit errors; valid integer steps resume as before.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 70 rerouted to `prompt-07` as anti-loop bridge before post-B27 alignment confirmation.

- [x] B26 Outcome: terminal-resume boundary behavior for `run_mfm` is explicit and contract-tested.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `flowmh/sampler/mfm_sampler.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: resume paths with no remaining steps no longer fail with stack-time errors; terminal/out-of-range boundary behavior is deterministic and documented.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 66 rerouted to `prompt-07` as anti-loop bridge before post-B26 alignment confirmation.

- [x] B19 Outcome: deferred package-index policy metadata consistency is enforced by guardrail automation.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/manifest/11_ci.md`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`
  - Acceptance signal: CI/docs guardrail fails when deferred-policy metadata (`owner`, `trigger`, `review date`) diverges across canonical release-governance docs.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-11 -> prompt-03`
  - Status: completed in Prompt-02 packet via metadata consistency parser/checks + CI `--metadata-only` guardrail step.

- [x] B21 Outcome: prompt-routing plan enforces a non-repeating prompt window guardrail.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/implementation/reports/prompt_execution_plan.md`, `checkbox.md`
  - Acceptance signal: routing updates detect and flag immediate prompt repeats inside a defined recent-packet window before recommendation finalization.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-02 packet via anti-loop packet parser/checks (`--routing-only`) and CI routing-guardrail step.

- [x] B22 Outcome: deferred-policy review-date cadence is freshness-enforced by automation.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`
  - Acceptance signal: stale review dates are flagged by guardrails with actionable failure guidance, and synchronized future-dated metadata passes.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet via stale-date detection in metadata guardrail (`--metadata-only`, optional `--today` override).

- [x] B23 Outcome: checkpoint migrator extensibility is exposed through explicit registration API with overwrite guards.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/checkpointing/__init__.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: migrators can be registered via API with deterministic validation and duplicate-protection; direct global mutation is no longer the primary supported extension path.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet via registration helper + overwrite guards + integration contract coverage.

- [x] B24 Outcome: concrete non-identity checkpoint migration path is implemented for payloads missing `flow_fourier_random`.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: at least one concrete non-identity migration path is contract-tested and resume behavior is explicit for legacy payloads missing `flow_fourier_random`.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet via built-in payload backfill for missing `flow_fourier_random`, explicit resume fallback to regenerated Fourier randomness, and integration contract coverage for v1/legacy + strict non-migrated field failures.

- [x] B25 Outcome: deterministic fallback behavior for missing-`flow_fourier_random` migrated payloads is explicit and contract-tested.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: repeated resumes from the same migrated payload lacking `flow_fourier_random` produce deterministic fallback behavior with fixed seed/runtime.
  - Suggested prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet via explicit deterministic fallback derivation from checkpoint key state, repeated-resume integration contracts, and synchronized checkpoint data-model/docs language.

- [ ] B10 Outcome: package-index publish automation remains policy-triggered and bounded until activation is approved.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`
  - Acceptance signal: if policy trigger is activated, trusted publishing is documented and executable for tag releases; otherwise defer metadata stays synchronized.
  - Suggested prompt chain: `prompt-11 -> prompt-02 -> prompt-03`
  - Status: deferred until policy trigger.

## Completed Baseline Bets (Prior Packet Series)

- [x] B1 release distribution policy and automation boundary (GitHub-only current scope).
- [x] B2 contributor onboarding baseline (`CONTRIBUTING.md` + runnable example).
- [x] B3 observability contract grounding to implemented runtime signals.
- [x] B4 simplex transform support with unit/integration coverage.
- [x] B5 artifact-feature alignment gate with milestone routing.
- [x] B6 release-gating numeric threshold policy (ESS/KSD/MMD).
- [x] B7 deterministic diagnostics baseline calibration envelope.
- [x] B8 threshold enforcement in release-readiness verification.
- [x] B9 post-threshold alignment closure rerun.
- [x] B12/B13 checkpoint payload envelope + deterministic loader behavior.
- [x] B14/B15 checkpoint compatibility contracts + release evidence integration.
- [x] B16/B17/B18 migration policy + hook + contract-test/evidence closure.
