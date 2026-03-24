# Decisions (ADRs)

## ADR-0001: Library-First MVP (No API/DB)

- **Context:** The prompt template defaults to a web app stack (FastAPI/Postgres/Redis). The actual need is a reusable, reliable sampling library.
- **Decision:** Ship a library-first MVP. Provide a CLI entrypoint for real usage. Defer service architecture to a later milestone (Option B).
- **Alternatives considered:**
  - Build a full service immediately (FastAPI + DB + queue). Rejected for MVP: too much surface area, slows iteration.
  - Keep everything as “experiment scripts” (status quo). Rejected: not production-usable, hard to test and integrate.
- **Consequences:** We must still meet “production quality” via packaging, typing, tests, and CI without relying on a server boundary.

## ADR-0002: JAX as the Primary Backend

- **Context:** The algorithm is naturally expressed in an autodiff-first, vectorized style; JAX provides PyTree ergonomics and accelerator support.
- **Decision:** Use JAX + Flax/Optax as the core backend.
- **Alternatives considered:**
  - PyTorch: better ecosystem for some users, but would require a rewrite and loses JAX-native PyTree ergonomics.
  - NumPy/SciPy: insufficient for autodiff and accelerators.
- **Consequences:** Public APIs should accept and return JAX arrays / PyTrees, with careful documentation around JIT and pure functions.

## ADR-0003: Build-vs-Buy for CNF + MCMC Components

- **Context:** We need local kernels (MALA/HMC), ODE integration, and flow training.
- **Decision:** Prefer maintained libraries where possible:
  - Local kernels: reuse BlackJAX-style kernels (or a minimal internal subset if dependency weight is a concern).
  - ODE: Diffrax for stability and performance.
  - NN/training: Flax/Optax.
- **Alternatives considered:**
  - Implement everything from scratch. Rejected: unnecessary maintenance burden and higher correctness risk.
  - Depend directly on many experimental repos. Rejected: reproducibility and API instability risk.
- **Consequences:** We will wrap external libraries behind internal interfaces to keep our public surface stable.

## ADR-0004: Test Suite Architecture by Intent (Unit/Integration/E2E + Data Contracts)

- **Context:** The initial pytest suite is flat under `tests/` and mixes compile-heavy orchestration tests with unit-level math contracts. The refactor mission requires explicit "range & completeness" (data contracts) tests as first-class modules across unit/integration/e2e.
- **Decision:** Partition tests under `tests/unit/`, `tests/integration/`, `tests/e2e/` with `tests/helpers/` for shared factories/assertions, and add required `data_contracts/` modules in each layer.
- **Alternatives considered:**
  - Keep a flat `tests/` layout and rely on file naming only. Rejected: hard to select subsets and to map tests to flows.
  - Use one top-level `contracts/` test area separate from pyramid. Rejected: contracts must be enforced at each layer (unit boundary, integration boundary, e2e artifacts).
- **Consequences:**
  - Marker-based suite selection becomes required (`unit`, `integration`, `e2e`, `slow`).
  - CI can run fast unit tests separately from slower integration/e2e tests while keeping a full-suite job as the default.

## ADR-0005: Remove Legacy Paper-Reproduction Folder From the Repo

- **Context:** Earlier iterations of this repository included a paper-reproduction folder that was not library-grade and introduced tooling/provenance issues (notably nested git repos) and ongoing maintenance noise.
- **Decision:** Remove the legacy reproduction folder and keep the repo focused on the `flowmh/` library, tests, and docs.
- **Alternatives considered:**
  - Keep it in-tree but excluded from packaging/lint/typecheck. Rejected: still adds noise and encourages bit-rot.
  - Move it to a separate repository or a git submodule. Deferred: valid future option if we want to publish reproduction code explicitly.
- **Consequences:**
  - Planning references now treat paper-reproduction code as external context, not a source-of-truth implementation.
  - The library must stand on its own with tests, contracts, and docs.

## ADR-0006: Architecture Coherence Baseline Uses Implemented Runtime Boundaries as Source-of-Truth

- **Context:** Architecture docs had drifted from code reality (container names/paths and implied runtime surfaces such as CLI/artifact outputs).
- **Decision:** Treat implemented runtime boundaries in `flowmh/` as canonical, refresh C4/arc42-style architecture docs to match those boundaries, and mark non-implemented surfaces as explicit TODO/deferred scope.
- **Alternatives considered:**
  - Keep roadmap surfaces documented as if currently available. Rejected: misleading for contributors and prompt routing.
  - Implement full CLI/artifact subsystem immediately to match old docs. Deferred: higher cost than this coherence packet.
- **Consequences:**
  - Architecture verdict is `GO_WITH_RISKS` until scope-claim drift and lint-command scope drift are closed.
  - Milestone planning now includes explicit architecture follow-up items for scope alignment and command hardening.

## ADR-0007: CLI Artifact Export MVP Uses JSON Config + JSONL Metrics + NPZ Samples with Pydantic Contracts

- **Context:** Milestone 3 required a first-class CLI workflow that writes reproducibility artifacts with explicit contracts and e2e verification.
- **Decision:** Implement `flowmh run --config ...` with:
  - `argparse` for command parsing,
  - pydantic schema models for CLI/config/metrics contracts,
  - artifact writer helpers that validate persisted outputs (`config.json`, `metrics.jsonl`, `samples.npz`).
- **Alternatives considered:**
  - Typer/Click CLI frameworks. Rejected for MVP: additional dependency/runtime surface without essential capability gain.
  - Ad-hoc dictionary validation for artifacts. Rejected: weaker contract guarantees and poorer error clarity.
- **Consequences:**
  - CLI behavior and artifact shape are now test-enforced by e2e data-contract coverage.
  - Future CLI expansion should preserve schema-version discipline (`RunArtifactConfig.schema_version`).

## ADR-0008: Repository Branding Uses a Hand-Authored SVG Source of Truth

- **Context:** FlowMH had no reusable logo asset. The task required a premium repo mark with an Apple-like visual restraint, but the environment does not currently expose `OPENAI_API_KEY` for image-generation tooling and the README needs a deterministic asset that renders well in git-based workflows.
- **Decision:** Add a hand-authored SVG logo under `docs/assets/branding/flowmh-logo.svg` and embed that vector asset directly in `README.md`.
- **Alternatives considered:**
  - Generate a bitmap logo via the OpenAI Image API. Rejected for this packet: blocked by missing local credentials and less deterministic for repo-native versioning.
  - Commit only a raster PNG. Rejected: less editable, less scalable, and a weaker source-of-truth for future brand variants.
- **Consequences:**
  - The repo now has a single editable branding source that is reviewable in diff form.
  - Future variants should derive from this SVG rather than becoming independent brand assets.
