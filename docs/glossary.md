# Glossary

## MFM

Markovian Flow Matching, the sampling approach implemented by this library.

## MALA

Metropolis-Adjusted Langevin Algorithm, the local gradient-based MH kernel.

## CNF

Continuous Normalizing Flow; used to define global proposal transforms.

## Tempering (`beta`)

A schedule parameter interpolating between base and target distributions.

## ESS

Effective Sample Size; here used to adapt tempering increments.

## Global kernel

Flow-informed MH step (`rwmh` or `imh`) applied periodically in the MFM loop.

## Checkpoint

Persisted run state used to resume MFM execution (`mfm_step_<step>.pkl`) with a versioned envelope (`kind`, `schema_version`, `payload`).

## Data contract tests

Tests that validate output shape/range/missingness and required fields.

## Docs manifest

Stable engineering docs describing what exists and why (`docs/manifest/*`).

## Docs implementation

Execution tracking docs describing what was done and what is next (`docs/implementation/*`).
