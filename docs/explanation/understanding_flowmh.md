# Understanding FlowMH: Problem Landscape, Core Ideas, and How This Repository Solves It

## TL;DR

FlowMH lives in the world of **sampling from difficult unnormalized probability densities**. That world is full of unpleasant compromises: local samplers are trustworthy but can mix slowly, while learned global moves can be ambitious but fragile.

This repository implements one specific answer to that problem: **Markovian Flow Matching (MFM)**, a paper-derived method that combines:

- local **MALA** steps,
- adaptive **ESS tempering**,
- and a **continuous normalizing flow (CNF)** used inside a Metropolis-Hastings global proposal.

After reading this page, you should understand:

- what class of sampling problems FlowMH targets,
- why those problems are hard,
- what the MFM idea is in plain language,
- how the core math maps to the code,
- and what this repository currently demonstrates versus what it does not yet demonstrate.

> [!IMPORTANT]
> FlowMH is currently strongest as a **reproducible research scaffold**. The repository audit does **not** yet support broad claims that this implementation already beats local-only MALA on the hard benchmark ladder shipped in the repo.

## 1. The Problem Landscape

Many Bayesian inference and statistical physics problems ask for samples from a density of the form

$$
\pi(x) \propto \exp(\ell(x)),
$$

where the normalizing constant is unknown and only the log density or its gradient is available.

That sounds manageable until the target becomes annoying in one of the standard ways:

- it has **multiple separated modes**,
- it has **sharp energy barriers**,
- it lives in a **high-dimensional latent space**,
- or it mixes local geometry with global structure.

### Why standard local MCMC struggles

Local samplers such as Random-Walk Metropolis or Langevin-style methods are usually good at exploring one neighborhood at a time. They can still struggle to:

- jump between well-separated modes,
- adapt to warped geometry,
- and use a finite compute budget efficiently when the target is rugged.

### Why learned global proposals are tricky

A learned proposal mechanism can, in principle, propose bigger jumps. But in MCMC that creates two immediate obligations:

1. the proposal must be paired with a valid **MH correction**,
2. the learned map must be stable enough that those proposals are not all rejected.

This is where methods like normalizing-flow-assisted MCMC enter the picture. They try to learn a transport map that makes the target easier to explore while preserving exactness through MH accept/reject logic.

### Where FlowMH sits

FlowMH sits in the “**local + learned global + correction**” family:

- **local** because it always keeps a MALA kernel in the loop,
- **learned global** because it trains a vector field and integrates a CNF,
- **corrected** because global proposals are wrapped in exact MH acceptance logic.

It also uses **tempering** to move gradually from a simple base distribution toward the full target.

## 2. What FlowMH Optimizes For

FlowMH is not trying to be everything.

It optimizes for:

- **clarity**: the method is decomposed into sampler, kernel, flow, tempering, target, and diagnostics modules,
- **testability**: sampler math and data contracts have unusually strong coverage for a research repo,
- **reproducibility**: PRNG-driven execution, deterministic checkpoints, and explicit artifact output,
- **comparability**: paper-derived targets and benchmark helpers are in-repo rather than external folklore.

It deliberately does **not** optimize first for:

- best-in-class wall-clock performance,
- automatic model-building or probabilistic programming,
- distributed production inference,
- or a polished UI.

The result is a library that is better at being inspected than at pretending uncertainty does not exist.

## 3. The Core Solution In Plain Language

FlowMH’s basic bet is simple:

1. take local gradient-based steps so the chain always has a reliable “boring but correct” move,
2. use the current particle cloud to train a time-dependent vector field,
3. turn that vector field into a continuous transport map,
4. make global proposals in the map’s reference space,
5. correct those proposals with MH so the chain still targets the right density.

The method is trying to get the best of both worlds:

- **MALA** gives stable local improvement,
- the **flow** tries to make larger moves plausible,
- **tempering** makes early training and exploration less brittle.

In plain English: FlowMH learns a change of coordinates on the fly, but never asks you to trust that change of coordinates blindly.

## 4. System / Pipeline Overview

```mermaid
flowchart LR
    A["Target log density log pi(x)"] --> B["Construct annealed target pi_beta"]
    B --> C["Run local MALA steps on current chains"]
    C --> D["Train flow-matching vector field on current particles"]
    D --> E["Integrate CNF forward/inverse maps"]
    E --> F["Propose global move in base space"]
    F --> G["Metropolis-Hastings correction"]
    G --> H["Accepted chain state"]
    H --> I["Diagnostics, betas, losses, artifacts"]
```

### The data moving through the loop

- the **target** supplies `log_prob`,
- the **tempering layer** defines the current `beta`,
- the **local kernel** evolves chain states,
- the **flow trainer** updates vector-field parameters from current samples,
- the **global kernel** uses those parameters to propose a larger move,
- the **sampler** stores outputs such as samples, flow losses, local acceptance, and global acceptance.

## 5. From Concept To Code

The easiest way to read FlowMH is concept-first rather than file-first.

```mermaid
flowchart TD
    A["Sampling loop"] --> B["sampler/"]
    A --> C["kernels/"]
    A --> D["flow/"]
    A --> E["tempering/"]
    A --> F["targets/"]
    A --> G["diagnostics/"]
    A --> H["artifacts/"]
    A --> I["tests/"]

    B --> B1["mala_sampler.py<br/>mfm_sampler.py"]
    C --> C1["mala.py<br/>global_flow.py"]
    D --> D1["training.py<br/>vector_field_net.py<br/>cnf.py"]
    E --> E1["ess.py"]
    F --> F1["toy.py<br/>mixture.py<br/>paper.py"]
    G --> G1["ksd.py<br/>mmd.py<br/>paper_benchmarks.py"]
    H --> H1["CLI artifact schemas and IO"]
    I --> I1["math, contract, and integration coverage"]
```

### Main code paths

[`flowmh/sampler/mfm_sampler.py`](../../flowmh/sampler/mfm_sampler.py)
Implements the orchestration loop for MFM. This is the best single file for understanding the runtime story: initialize base and annealed targets, train the flow, run local steps, occasionally run a global step, and record outputs.

[`flowmh/kernels/mala.py`](../../flowmh/kernels/mala.py)
Contains the local kernel. It handles the proposal, reverse proposal correction, and accept/reject decision in log space.

[`flowmh/flow/training.py`](../../flowmh/flow/training.py)
Defines the flow-matching loss and one-step optimizer update. This is where the repository connects the paper’s training idea to actual samples from the current chain state.

[`flowmh/flow/vector_field_net.py`](../../flowmh/flow/vector_field_net.py)
Defines the vector-field architecture. It is **Eq.-18-style** relative to the paper, not a guaranteed exact architectural match.

[`flowmh/flow/cnf.py`](../../flowmh/flow/cnf.py)
Turns the learned vector field into forward and inverse continuous-time maps while tracking log-determinants.

[`flowmh/kernels/global_flow.py`](../../flowmh/kernels/global_flow.py)
Wraps the flow in a valid MH step. This is the file that decides whether the learned transport is actually allowed to influence the chain.

[`flowmh/tempering/ess.py`](../../flowmh/tempering/ess.py)
Computes the next annealing level `beta` by targeting an effective sample size threshold.

[`flowmh/diagnostics/paper_benchmarks.py`](../../flowmh/diagnostics/paper_benchmarks.py)
Defines the paper-derived benchmark runner and the metrics used by the current audit, including KSD, MMD, mode coverage, and task-specific summary statistics.

## 6. Mathematical / Algorithmic Foundations

This section keeps only the math that directly clarifies the implementation.

### 6.1 MALA: local proposals with an MH correction

In FlowMH, the local proposal in [`mala.py`](../../flowmh/kernels/mala.py) is

$$
y = x + h \nabla \log \pi(x) + \sqrt{2h}\,\xi, \qquad \xi \sim \mathcal{N}(0, I),
$$

where `h` is `step_size`.

Because this proposal is asymmetric, the kernel applies the usual MH correction:

$$
\log \alpha(x, y) =
\bigl[\log \pi(y) + \log q(x \mid y)\bigr]
- \bigl[\log \pi(x) + \log q(y \mid x)\bigr].
$$

That is why the implementation computes both `log_q_y_given_x` and `log_q_x_given_y` before deciding whether to accept.

### 6.2 Tempering: move from an easy density to the real one

FlowMH interpolates between a base density `p_0` and the target `\pi` using

$$
\log \pi_\beta(x) = \beta \log \pi(x) + (1 - \beta)\log p_0(x),
\qquad \beta \in [0, 1].
$$

At `beta = 0`, you are at the base distribution. At `beta = 1`, you are at the true target.

[`ess.py`](../../flowmh/tempering/ess.py) chooses the next `beta` so that importance weights between successive temperatures keep the effective sample size near a requested fraction of the particle count.

### 6.3 Flow matching: learn a vector field from samples

[`training.py`](../../flowmh/flow/training.py) uses a conditional flow-matching loss built around a path between a reference sample `x_0` and a target-side sample `x_1`.

The code constructs

$$
x_t = t x_1 + s(t)x_0,
\qquad
s(t) = 1 - (1 - \sigma_{\min}) t,
$$

and trains a vector field `v_\theta` to match a target velocity:

$$
\mathcal{L}(\theta)
=
\mathbb{E}\bigl[\lVert v_\theta(x_t, t, \beta) - v_{\text{target}}(x_0, x_1, t) \rVert^2\bigr].
$$

The repo implementation follows the **Flow Matching / MFM path idea**, but the exact network parameterization is a repo-level implementation choice rather than a proof of identical paper fidelity.

### 6.4 CNFs: change of variables through an ODE

[`cnf.py`](../../flowmh/flow/cnf.py) interprets the learned vector field as an ODE:

$$
\frac{dx}{dt} = v_\theta(x, t, \beta).
$$

The corresponding log-determinant evolves by the divergence of the vector field:

$$
\frac{d}{dt}\log \left| \det J_{\phi_t}(u_0) \right|
=
\nabla \cdot v_\theta(x(t), t, \beta).
$$

That is why the implementation integrates an augmented state containing both position and log-determinant, and why it supports both exact and Hutchinson-style trace estimation.

### 6.5 Global MH in flow space

The global kernel in [`global_flow.py`](../../flowmh/kernels/global_flow.py) does something subtle but important:

1. map the current state `x` back to reference-space coordinates `u`,
2. make a proposal in that reference space,
3. map the proposal forward again,
4. compute the correct MH ratio including the Jacobian terms.

For the independence-MH variant, the proposal density involves the base Gaussian plus the inverse-map Jacobian. For the random-walk variant, the log-acceptance ratio can be written in the pullback target:

$$
\log \pi_u(u) = \log \pi(\phi(u)) + \log \left| \det J_\phi(u) \right|.
$$

This is the exactness-preserving step. The flow is allowed to be useful, but it is not allowed to be trusted without correction.

## 7. Related Work And Relevant Papers

The repository already grounds these references in [`docs/artifacts/index.json`](../artifacts/index.json). This section is the short teaching version.

### Core references

- **Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows**  
  Paper PDF in repo: [NeurIPS 2024 paper](../../NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf)  
  This is the primary algorithm reference. FlowMH is inspired by and partially aligned with this method, but the repository audit treats FlowMH as a separate implementation.

- **albcab/mfm reference implementation**  
  [GitHub](https://github.com/albcab/mfm)  
  Useful for benchmark definitions, hyperparameter surface, and paper-to-code comparison.

- **Flow Matching for Generative Modeling**  
  [OpenReview](https://openreview.net/forum?id=PqvMRDCJT9t)  
  Introduces the conditional flow-matching objective and path construction that underpin the training story in `flow/training.py`.

- **Neural Ordinary Differential Equations**  
  [arXiv](https://arxiv.org/abs/1806.07366)  
  The conceptual base for treating a learned vector field as a continuous-time transformation.

- **FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models**  
  [OpenReview](https://openreview.net/forum?id=rJxgknCcK7)  
  Important for CNF log-determinant handling and Hutchinson-style divergence estimation.

### MCMC and diagnostics references

- **Exponential Convergence of Langevin Distributions and Their Discrete Approximations**  
  [PDF](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/Langevin/RobertsTweedieBernoulli1996.pdf)  
  Classical MALA reference. Use this to sanity-check the local kernel.

- **Measuring Sample Quality with Stein's Method**  
  [NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper/2015/file/698d51a19d8a121ce581499d7b701668-Paper.pdf)  
  Background for the KSD metric used in the benchmark runner.

- **A Kernel Two-Sample Test**  
  [JMLR](https://www.jmlr.org/papers/v13/gretton12a.html)  
  Background for the MMD metric used on synthetic mixture benchmarks.

- **NeuTra-lizing Bad Geometry in Hamiltonian Monte Carlo Using Neural Transport**  
  [arXiv](https://arxiv.org/abs/1903.03704)  
  Helpful for placing FlowMH in the larger family of transport-assisted MCMC methods.

### Benchmark domain references

- **Log Gaussian Cox Processes**  
  [DOI](https://doi.org/10.1111/1467-9469.00115)  
  Background for the LGCP benchmark family implemented in [`paper.py`](../../flowmh/targets/paper.py).

- **An Eyring-Kramers Law for the Stochastic Allen-Cahn Equation in Dimension Two**  
  [DOI](https://doi.org/10.1214/17-EJP54)  
  Background context for the Allen-Cahn benchmark family used by the MFM paper and mirrored here in reduced form.

### Suggested reading order

1. MFM paper  
2. Flow Matching  
3. Neural ODE  
4. FFJORD  
5. MALA reference  
6. Diagnostics papers  
7. Benchmark-domain papers  
8. FlowMH’s [Research Audit](../implementation/reports/repo_audit.md)

## 8. End-To-End Mental Model

Imagine you call `run_mfm` on a difficult target.

First, FlowMH builds a simple Gaussian base distribution and an annealed target that starts closer to that base than to the full problem. The chain state is initialized, including current log probabilities and gradients.

Then each loop iteration does three kinds of work:

- it may update `beta` using ESS logic,
- it performs local MALA movement on the current annealed target,
- it trains the vector field on the current sample cloud.

Every `kq + 1` iterations, FlowMH also tries a global move. It maps the current point into reference space, makes a proposal there, maps back through the CNF, and accepts or rejects using the exact MH ratio. If the learned flow is helping, that move creates larger state changes without biasing the stationary distribution. If it is not helping, the MH correction mostly says “no”.

That last sentence is important: a disappointing flow should hurt efficiency, not correctness.

## 9. When This Approach Works Well / When It Doesn't

### Works well when

- you want a compact research implementation of local-plus-global MCMC,
- you care about inspectable math and tests,
- you want paper-derived benchmarks inside the repo,
- you need a baseline for experimenting with flow-assisted sampling ideas.

### Struggles when

- you need a proven production sampler today,
- you expect benchmark superiority to already be established,
- you need large-scale tuned runs beyond the repo’s CPU-first defaults,
- you need exact paper reproduction without additional architecture and hyperparameter work.

### Current repository evidence

The current audit result is conservative:

| Question | Current repo answer |
| --- | --- |
| Is the sampler math internally consistent? | Yes, broadly supported by tests and audit. |
| Is the repo useful for learning and experimentation? | Yes. |
| Does this implementation currently show clear hard-target wins over local-only MALA? | No. |
| Should public messaging be conservative? | Absolutely. |

See [Research Audit](../implementation/reports/repo_audit.md) and [Literature Review](../manifest/20_literature_review.md) for the full evidence trail.

## 10. Practical Reading Guide For The Codebase

Read the repository in this order:

1. [`README.md`](../../README.md) for the public entrypoints and actual commands
2. [`flowmh/sampler/mfm_sampler.py`](../../flowmh/sampler/mfm_sampler.py) for the orchestration story
3. [`flowmh/kernels/mala.py`](../../flowmh/kernels/mala.py) and [`flowmh/kernels/global_flow.py`](../../flowmh/kernels/global_flow.py) for the transition logic
4. [`flowmh/flow/training.py`](../../flowmh/flow/training.py), [`flowmh/flow/vector_field_net.py`](../../flowmh/flow/vector_field_net.py), and [`flowmh/flow/cnf.py`](../../flowmh/flow/cnf.py) for the learned transport
5. [`flowmh/tempering/ess.py`](../../flowmh/tempering/ess.py) for the annealing schedule
6. [`flowmh/diagnostics/paper_benchmarks.py`](../../flowmh/diagnostics/paper_benchmarks.py) and [`scripts/run_paper_benchmarks.py`](../../scripts/run_paper_benchmarks.py) for current evidence
7. [`tests/`](../../tests) for what the repo considers invariant

If you only read one implementation file, make it `mfm_sampler.py`. If you only read one validation artifact, make it the research audit.

## 11. Glossary

- **Unnormalized target**: a density known only up to a constant factor.
- **MALA**: Metropolis-adjusted Langevin algorithm, a gradient-informed local MCMC method.
- **MH correction**: the accept/reject step that preserves the intended stationary distribution.
- **Tempering / annealing**: solving an easy version of the problem first and then moving toward the hard version.
- **ESS**: effective sample size; here used to choose the next annealing level.
- **Vector field**: a learned function telling the continuous flow how to move a point through state space.
- **CNF**: continuous normalizing flow, a change of variables defined by an ODE.
- **Pullback target**: the target density expressed in the reference coordinates induced by the flow map.
- **KSD**: kernel Stein discrepancy, a sample-quality diagnostic.
- **MMD**: maximum mean discrepancy, a distribution-comparison diagnostic.

## 12. Further Exploration

- [Docs Index](../INDEX.md)
- [Architecture](./architecture.md)
- [Design Decisions](./design_decisions.md)
- [Research Audit](../implementation/reports/repo_audit.md)
- [Literature Review](../manifest/20_literature_review.md)
- [Quickstart](../getting_started/quickstart.md)
- [Interpret Outputs](../how_to/interpret_outputs.md)
- [`scripts/run_mfm_mixture_example.py`](../../scripts/run_mfm_mixture_example.py)
- [`scripts/run_paper_benchmarks.py`](../../scripts/run_paper_benchmarks.py)
- [`tests/integration/diagnostics/test_paper_benchmark_runner.py`](../../tests/integration/diagnostics/test_paper_benchmark_runner.py)
