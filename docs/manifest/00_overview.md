# Overview

## Core Objective

### Objective

We are building `flowmh`, a JAX-first Markovian Flow Matching (MFM) sampling library, for applied scientists and ML researchers so they can reliably sample from difficult unnormalized targets with reproducible local and flow-informed global MCMC steps.

### Non-goals

- Build a probabilistic programming language or model compiler.
- Operate a hosted service, web UI, or job orchestration platform.
- Ship distributed multi-host sampling in the current MVP scope.
- Automatically derive all constrained reparameterizations beyond current transform support.

### Success Metrics

- CI stays green on the canonical quality gate commands in `.github/workflows/ci.yml`: `ruff check .`, `ruff format --check .`, `pyright`, and `pytest`.
- Public API quickstart paths for `run_mala` and `run_mfm` remain runnable and shape-correct (sources: `README.md`, `flowmh/__init__.py`).
- Integration tests for Gaussian MALA and Gaussian MFM pass (source: `tests/integration/sampler/`).
- Checkpoint/resume determinism for MFM remains verified (source: `tests/integration/sampler/test_mfm_checkpoint_resume.py`).

### Constraints

- Security: checkpoint files are pickle-based and are only for trusted/local inputs.
- Compliance/licensing: package metadata declares MIT; license posture must stay explicit in repo docs and packaging metadata.
- Performance: default workflows must run on Python 3.11 + JAX on local developer hardware.
- Cost/operability: no always-on managed infrastructure; library-first local workflow.

### Do Not Break Invariants

- Keep top-level exports stable in `flowmh/__init__.py`: `run_mala`, `run_mfm`, `MALAConfig`, `RunConfig`, `MFMConfig`, and `Target`.
- Preserve explicit PRNG-key driven randomness for deterministic/reproducible runs.
- Preserve numerically stable MH acceptance behavior in kernels (log-space acceptance paths).
- Preserve `run_mfm` checkpoint/resume behavior with deterministic continuation under fixed seeds/config.

### Primary User Journeys

1. Researcher installs dependencies and runs batched MALA on a toy target to validate environment and API usage.
2. Practitioner configures and runs MFM with tempering on a difficult target and inspects sample/beta outputs.
3. Long-run operator enables checkpoint writing and resumes from checkpoint after interruption.
4. Contributor changes code and runs lint/type/test commands to keep CI-equivalent gates green.
5. Research engineer uses toy targets to prototype algorithm changes before applying domain-specific targets.

## Target Users

- Applied scientists who need robust sampling from differentiable, unnormalized targets.
- ML researchers who need an inspectable and testable MFM implementation baseline.
- Contributors maintaining the research-to-production bridge (code, tests, docs, CI).

## Key Workflows

- Define target log density (`log_prob`) and initialize chain states.
- Configure `RunConfig` for MALA or `MFMConfig` for the MFM core loop.
- Run sampler entrypoints and consume returned sample/diagnostic tensors.
- Optionally persist and resume MFM checkpoints for long-running jobs.
- Validate changes via repo test suites and update execution docs (`00_status.md`, `03_worklog.md`).

## What This Project Is

FlowMH is a library-first implementation of Markovian Flow Matching. It combines local gradient-based MCMC steps (MALA), flow-informed global proposals, optional ESS-based tempering, and on-the-fly flow training.

The bundled NeurIPS 2024 paper PDF is reference context; this repository's scope is the reusable sampling library and its testable engineering surface.
