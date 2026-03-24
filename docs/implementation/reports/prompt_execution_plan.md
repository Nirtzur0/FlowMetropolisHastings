# Prompt Execution Plan (Prompt-00 Reroute, Non-Repeating)

## 2026-03-22 Current Override Packet

- Trigger: explicit user request for a repo logo with an Apple-inspired design language.
- Inferred cycle stage: `Build`
- Appetite: `small`

### Immediate Prompt IDs (Ordered)

1. `prompt-02-app-development-playbook`
2. `prompt-05-readme-onboarding`

### Why now

- No reusable repository logo asset exists in the current tree.
- `README.md` is the highest-value surface for a conservative first integration.

### Expected Deliverables In This Packet

- `docs/assets/branding/flowmh-logo.svg`
- `README.md`
- `docs/manifest/03_decisions.md`
- `docs/implementation/checklists/01_plan.md`
- `docs/implementation/00_status.md`
- `docs/implementation/03_worklog.md`

### Deferred / Not Now

- bitmap/logo export variants committed to the repo
- social/share-card artwork
- a full brand system beyond the single repo logo

- Generated: `2026-02-09`
- Target repo: `/Users/nirtzur/Documents/projects/FlowMH`
- Routing mode: prompt-first (manual Prompt-00 scoring from current repo evidence)
- Inferred cycle stage: `Execution` (post Prompt-03 post-B26 alignment confirmation packet)
- Appetite: `small` (1 focused packet)

## Repo-State Signals

- `prompt-03` post-B26 alignment confirmation packet completed:
  - alignment verdict remains `ALIGNED` after B26 terminal-resume boundary closure + post-B26 reroute bridge sequencing.
  - Evidence: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`.
- Remaining open scope:
  - run post-B27 alignment confirmation gate.
  - Evidence: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`.
- Loop guard:
  - enforce anti-loop check via `python3 scripts/ci_guardrails.py --routing-only` (default recent window: 3 completed packets).

## Candidate Scoring (Prompt-00 Rubric)

| Prompt ID | Category | Urgency (0-5) | Coverage (0-5) | Evidence (0-5) | Effort Penalty (0-3) | Total | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `prompt-03-alignment-review-gate` | alignment | 5 | 5 | 5 | 1 | 14 | **Selected now** |
| `prompt-07-repo-audit-checklist` | audit/reroute | 1 | 2 | 5 | 1 | 7 | Completed in packet 70; defer rerun |
| `prompt-02-app-development-playbook` | implementation/integration | 1 | 2 | 5 | 1 | 7 | Completed in packet 69; defer rerun |
| `prompt-07-repo-audit-checklist` | audit/reroute | 1 | 2 | 5 | 1 | 7 | Defer until next material implementation delta |
| `prompt-11-docs-diataxis-release` | docs/release | 1 | 2 | 5 | 1 | 7 | Defer until deferred-policy review trigger |

## Immediate Prompt IDs (Ordered)

1. `prompt-03-alignment-review-gate`

### Why now

- Post-B26 alignment verdict is refreshed and remains `ALIGNED`.
- The highest-value non-repeating next step is running post-B27 alignment confirmation after the reroute bridge.

### Dependencies

- `charter-prompt-system.md`
- `guardrails-repo-change.md`

### Expected deliverables in this packet

- `docs/implementation/checklists/07_alignment_review.md`
- `docs/implementation/reports/alignment_review.md`
- `docs/implementation/reports/prompt_execution_plan.md`
- `docs/implementation/00_status.md`
- `docs/implementation/03_worklog.md`

## Deferred / Not-Now Prompt IDs

- `prompt-07-repo-audit-checklist` (completed in packet 70; rerun only if anti-loop bridge is needed before next `prompt-03`)
- `prompt-14-improvement-direction-bet-loop` (rerun after post-B27 alignment confirmation)
- `prompt-02-app-development-playbook` (completed in packet 69; rerun after next improvement-direction reroute)
- `prompt-11-docs-diataxis-release` (rerun on/after 2026-03-15 deferred-policy review or policy trigger)
- `prompt-15-artifact-feature-alignment-gate` (completed now; rerun only if material evidence shifts)
- `prompt-09-tests-refactor-suite` (rerun only if new contract gaps appear)

## Exploration Prompt IDs (Relevant, Not Selected Now)

- `prompt-02-app-development-playbook`
- `prompt-14-improvement-direction-bet-loop`
- `prompt-03-alignment-review-gate`
- `prompt-07-repo-audit-checklist`
- `prompt-11-docs-diataxis-release`
- `prompt-15-artifact-feature-alignment-gate`

## Packet Sizing Note

- Recommended packet size: 1 focused alignment confirmation packet.
- Scope-cut order if blocked:
  - (1) update alignment checklist + report,
  - (2) sync milestones/status/worklog and next non-repeating recommendation.

## Packet Order (Updated)

- Packet 1 (completed): `prompt-05-readme-onboarding`
- Packet 2 (completed): `prompt-02-app-development-playbook` scoped to B2 onboarding baseline
- Packet 3 (completed): `prompt-02-app-development-playbook` scoped to B3 observability grounding
- Packet 4 (completed): `prompt-09-tests-refactor-suite` scoped to O1 diagnostics parity
- Packet 5 (completed): `prompt-02-app-development-playbook` scoped to B4 simplex implementation/tests
- Packet 6 (completed): `prompt-09-tests-refactor-suite` scoped to Deliverable 3 closeout and verification sync
- Packet 7 (completed): `prompt-02-app-development-playbook` scoped to Milestone 3 CLI/artifact implementation
- Packet 8 (completed): `prompt-10-tests-stabilization-loop` scoped to CLI/artifact runtime stabilization
- Packet 9 (completed): `prompt-11-docs-diataxis-release` scoped to post-Milestone-3 release/docs sync
- Packet 10 (completed): `prompt-15-artifact-feature-alignment-gate` scoped to post-O2 alignment refresh
- Packet 11 (completed): `prompt-03-alignment-review-gate` scoped to post-prompt-15 objective drift recheck
- Packet 12 (completed): `prompt-11-docs-diataxis-release` scoped to RC evidence packet + deferred-policy governance metadata
- Packet 13 (completed): `prompt-14-improvement-direction-bet-loop` scoped to release-quality threshold policy shaping
- Packet 14 (completed): `prompt-09-tests-refactor-suite` scoped to threshold calibration + enforcement
- Packet 15 (completed): `prompt-03-alignment-review-gate` scoped to post-threshold alignment closure
- Packet 16 (completed): `prompt-11-docs-diataxis-release` scoped to RC execution evidence + threshold recalibration governance
- Packet 17 (completed): `prompt-15-artifact-feature-alignment-gate` scoped to post-governance artifact/release alignment refresh
- Packet 18 (completed): `prompt-10-tests-stabilization-loop` scoped to diagnostics threshold repeated-run confidence
- Packet 19 (completed): `prompt-02-app-development-playbook` scoped to RC evidence capture automation
- Packet 20 (completed): `prompt-09-tests-refactor-suite` scoped to artifact payload compatibility contract expansion
- Packet 21 (completed): `prompt-03-alignment-review-gate` scoped to post-O2 alignment confirmation
- Packet 22 (completed): `prompt-07-repo-audit-checklist` scoped to non-repeating reroute refresh
- Packet 23 (completed): `prompt-11-docs-diataxis-release` scoped to RC artifact-compatibility gate evidence sync
- Packet 24 (completed): `prompt-14-improvement-direction-bet-loop` scoped to checkpoint compatibility/versioning direction lock
- Packet 25 (completed): `prompt-02-app-development-playbook` scoped to checkpoint version-tagged payload envelope implementation
- Packet 26 (completed): `prompt-11-docs-diataxis-release` scoped to checkpoint compatibility gate evidence integration
- Packet 27 (completed): `prompt-03-alignment-review-gate` scoped to post-B12/B13/B14/B15 alignment confirmation
- Packet 28 (completed): `prompt-15-artifact-feature-alignment-gate` scoped to post-checkpoint-chain artifact/routing refresh
- Packet 29 (completed): `prompt-07-repo-audit-checklist` scoped to post-checkpoint-chain reroute refresh (O5)
- Packet 30 (completed): `prompt-11-docs-diataxis-release` scoped to post-checkpoint-chain release-doc/readiness consistency refresh
- Packet 31 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-checkpoint-chain migration-direction framing
- Packet 32 (completed): `prompt-02-app-development-playbook` scoped to checkpoint migration/normalization hook implementation (B17)
- Packet 33 (completed): `prompt-09-tests-refactor-suite` scoped to migration contract-test coverage + release evidence mapping (B18)
- Packet 34 (completed): `prompt-03-alignment-review-gate` scoped to post-B18 closure confirmation
- Packet 35 (completed): `prompt-15-artifact-feature-alignment-gate` scoped to post-B18 artifact-feature alignment refresh
- Packet 36 (completed): `prompt-07-repo-audit-checklist` scoped to post-B18 reroute-map refresh (`O5`)
- Packet 37 (completed): `prompt-03-alignment-review-gate` scoped to post-audit alignment confirmation
- Packet 38 (completed): `prompt-11-docs-diataxis-release` scoped to deferred-distribution policy metadata consistency maintenance
- Packet 39 (completed): `prompt-03-alignment-review-gate` scoped to post-maintenance alignment confirmation
- Packet 40 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-maintenance improvement-direction reroute
- Packet 41 (completed): `prompt-02-app-development-playbook` scoped to `B19` deferred-policy metadata consistency guardrail implementation
- Packet 42 (completed): `prompt-11-docs-diataxis-release` scoped to post-B19 release-doc/readiness synchronization
- Packet 43 (completed): `prompt-03-alignment-review-gate` scoped to post-B19 alignment confirmation
- Packet 44 (completed): `prompt-02-app-development-playbook` scoped to B21 routing anti-loop guardrail implementation
- Packet 45 (completed): `prompt-07-repo-audit-checklist` scoped to post-B21 reroute refresh and loop-guard verification
- Packet 46 (completed): `prompt-11-docs-diataxis-release` scoped to post-B21 governance/docs non-repeating bridge packet
- Packet 47 (completed): `prompt-03-alignment-review-gate` scoped to post-B21 reroute alignment confirmation
- Packet 48 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B21 chain improvement-direction reroute
- Packet 49 (completed): `prompt-02-app-development-playbook` scoped to `B22` deferred-policy review-date freshness guardrail implementation
- Packet 50 (completed): `prompt-07-repo-audit-checklist` scoped to post-B22 reroute refresh + anti-loop compliance bridge
- Packet 51 (completed): `prompt-03-alignment-review-gate` scoped to post-B22 alignment confirmation
- Packet 52 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B22 chain improvement-direction reroute
- Packet 53 (completed): `prompt-02-app-development-playbook` scoped to `B23` checkpoint migrator registration API hardening
- Packet 54 (completed): `prompt-07-repo-audit-checklist` scoped to post-B23 reroute refresh + anti-loop bridge before `prompt-03`
- Packet 55 (completed): `prompt-03-alignment-review-gate` scoped to post-B23 alignment confirmation
- Packet 56 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B23 chain improvement-direction reroute
- Packet 57 (completed): `prompt-02-app-development-playbook` scoped to `B24` non-identity checkpoint migration closure
- Packet 58 (completed): `prompt-07-repo-audit-checklist` scoped to post-B24 reroute refresh + anti-loop bridge before `prompt-03`
- Packet 59 (completed): `prompt-03-alignment-review-gate` scoped to post-B24 alignment confirmation
- Packet 60 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B24 chain improvement-direction reroute
- Packet 61 (completed): `prompt-02-app-development-playbook` scoped to `B25` deterministic fallback contract for missing-`flow_fourier_random` migrated payloads
- Packet 62 (completed): `prompt-07-repo-audit-checklist` scoped to post-B25 reroute refresh + anti-loop bridge before `prompt-03`
- Packet 63 (completed): `prompt-03-alignment-review-gate` scoped to post-B25 alignment confirmation
- Packet 64 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B25 chain improvement-direction reroute
- Packet 65 (completed): `prompt-02-app-development-playbook` scoped to `B26` terminal-resume boundary contract implementation
- Packet 66 (completed): `prompt-07-repo-audit-checklist` scoped to post-B26 reroute refresh + anti-loop bridge before `prompt-03`
- Packet 67 (completed): `prompt-03-alignment-review-gate` scoped to post-B26 alignment confirmation
- Packet 68 (completed): `prompt-14-improvement-direction-bet-loop` scoped to post-B26 chain improvement-direction reroute
- Packet 69 (completed): `prompt-02-app-development-playbook` scoped to `B27` checkpoint step validation contract
- Packet 70 (completed): `prompt-07-repo-audit-checklist` scoped to post-B27 reroute refresh + anti-loop bridge before `prompt-03`
- Packet 71 (recommended now): `prompt-03-alignment-review-gate` scoped to post-B27 alignment confirmation
- Packet 72 (next): `prompt-14-improvement-direction-bet-loop` scoped to post-B27 chain improvement-direction reroute
