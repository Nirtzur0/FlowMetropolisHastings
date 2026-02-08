# Overview

## What This Project Is

FlowMH is a production-grade Python library for **Markovian Flow Matching (MFM)**: an adaptive MCMC algorithm that combines:

- a **local** gradient-based Markov kernel (e.g., MALA/HMC),
- a **global** flow-informed MH kernel built from a **continuous normalizing flow (CNF)**,
- an **adaptive tempering** schedule to discover and mix across modes,

and trains the CNF **on-the-fly** using a flow-matching objective estimated from the current ensemble of chains.

The starting point is the NeurIPS 2024 paper *“Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows”* (Cabezas, Sharrock, Nemeth). Earlier iterations of this repository also contained a paper-reproduction folder; it was removed to keep the codebase focused on the library and to avoid provenance/tooling issues from nested repos.

## Primary Users

- Applied scientists and engineers who need **robust sampling** from unnormalized targets in challenging regimes (high dimension, multimodality).
- ML researchers who need a **clean, testable implementation** of the algorithm to benchmark and extend.

## What “Success” Looks Like

- A stable, well-tested `flowmh` (name TBD) package that can be dropped into real inference problems:
  - PyTree parameter support (JAX native).
  - Constrained parameter handling via transforms.
  - Stable log-space acceptance logic.
  - Reproducible runs, checkpoint/resume, and clear diagnostics.
