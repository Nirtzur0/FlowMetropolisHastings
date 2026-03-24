# FlowMH Docs

FlowMH is a JAX-first Markovian Flow Matching sampling library for researchers and practitioners who need robust MCMC workflows with reproducible engineering guardrails.

Quick Links: [Understanding FlowMH](./explanation/understanding_flowmh.md) · [Getting Started](./getting_started/quickstart.md) · [Tutorials](./tutorials/README.md) · [How-To](./how_to/run_end_to_end.md) · [Reference](./reference/configuration.md) · [Troubleshooting](./troubleshooting.md) · [Contributing](../CONTRIBUTING.md)

## Navigation

- Getting Started
  - [Installation](./getting_started/installation.md)
  - [Quickstart](./getting_started/quickstart.md)
- Tutorials
  - [Tutorials Index](./tutorials/README.md)
- How-To Guides
  - [Configuration](./how_to/configuration.md)
  - [Run End-to-End](./how_to/run_end_to_end.md)
  - [Interpret Outputs](./how_to/interpret_outputs.md)
  - [Upgrade Notes Template](./how_to/upgrade_notes_template.md)
- Reference
  - [CLI Reference](./reference/cli.md)
  - [Configuration Reference](./reference/configuration.md)
  - [Data Formats](./reference/data_formats.md)
  - [Versioning Policy](./reference/versioning_policy.md)
  - [Release Workflow](./reference/release_workflow.md)
- Explanation
  - [Understanding FlowMH](./explanation/understanding_flowmh.md)
  - [Architecture](./explanation/architecture.md)
  - [Design Decisions](./explanation/design_decisions.md)
- Operations
  - [Troubleshooting](./troubleshooting.md)
  - [Contributing](../CONTRIBUTING.md)
  - [Glossary](./glossary.md)

## Release Discipline

- [Changelog](../CHANGELOG.md)
- [Release Readiness Checklist](./implementation/checklists/06_release_readiness.md)

## Engineering Docs (Internal)

Manifest (stable engineering reference):
- [Overview](./manifest/00_overview.md)
- [Architecture](./manifest/01_architecture.md)
- [Tech Stack](./manifest/02_tech_stack.md)
- [Decisions (ADRs)](./manifest/03_decisions.md)
- [API Contracts](./manifest/04_api_contracts.md)
- [Data Model](./manifest/05_data_model.md)
- [Security](./manifest/06_security.md)
- [Observability](./manifest/07_observability.md)
- [Deployment](./manifest/08_deployment.md)
- [Runbook](./manifest/09_runbook.md)
- [Testing](./manifest/10_testing.md)
- [CI](./manifest/11_ci.md)
- [Conventions](./manifest/12_conventions.md)

Implementation (execution tracking):
- [Status](./implementation/00_status.md)
- [Worklog](./implementation/03_worklog.md)
- [Plan Checklist](./implementation/checklists/01_plan.md)
- [Milestones](./implementation/checklists/02_milestones.md)
- [Improvement Bets](./implementation/checklists/03_improvement_bets.md)
- [Architecture Coherence](./implementation/checklists/00_architecture_coherence.md)
- [Alignment Review](./implementation/checklists/07_alignment_review.md)
- [Artifact-Feature Alignment](./implementation/checklists/08_artifact_feature_alignment.md)
- [Release Readiness](./implementation/checklists/06_release_readiness.md)
- [Prompt Execution Plan](./implementation/reports/prompt_execution_plan.md)
- [PRD](./implementation/reports/prd.md)
- [Architecture Coherence Report](./implementation/reports/architecture_coherence_report.md)
- [Alignment Review Report](./implementation/reports/alignment_review.md)
- [Artifact-Feature Alignment Report](./implementation/reports/artifact_feature_alignment.md)
- [Improvement Directions Report](./implementation/reports/improvement_directions.md)
- [Project Plan](./implementation/reports/project_plan.md)
- [Test Landscape](./implementation/reports/test_landscape.md)
- [Test Architecture Plan](./implementation/reports/test_architecture_plan.md)
- [Test Stabilization Report](./implementation/reports/test_stabilization_final_report.md)

## Where To Look Next

- New users: start at [Understanding FlowMH](./explanation/understanding_flowmh.md), then [Installation](./getting_started/installation.md) -> [Quickstart](./getting_started/quickstart.md).
- Power users: go to [Configuration](./how_to/configuration.md) -> [Run End-to-End](./how_to/run_end_to_end.md) -> [Interpret Outputs](./how_to/interpret_outputs.md).
- Contributors: start with [Contributing](../CONTRIBUTING.md), then use [Milestones](./implementation/checklists/02_milestones.md) + [Architecture Coherence](./implementation/checklists/00_architecture_coherence.md).

## Bet Scope (Prompt-11)

- Appetite: **medium**
- Now: establish full Diataxis baseline and release-discipline docs.
- Not now:
  - package-index publish automation (for example PyPI)
  - expanded user tutorials for multimodal/advanced targets

## Remaining Improvements

- Expand runnable examples in `scripts/` and tutorials beyond the current onboarding baseline.
- Revisit package-index publish automation and signing/provenance policy only when distribution scope expands beyond GitHub Releases.
