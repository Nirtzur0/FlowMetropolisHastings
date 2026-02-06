from __future__ import annotations

from typing import Callable, Optional, Any

import numpy as np
import torch

from diffmcmc.core.kernels import RWMKernel, MALAKernel, AbstractKernel
from diffmcmc.core.mh import DiffusionMH
from diffmcmc.proposal.flow import FlowProposal
from diffmcmc.targets.banana import BananaTarget
from diffmcmc.targets.funnel import FunnelTarget
from diffmcmc.targets.mog import GaussianMixtureTarget


def make_standard_normal_log_prob(dim: int) -> Callable[[torch.Tensor], torch.Tensor]:
    dim = int(dim)

    def log_prob(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x_ = x.unsqueeze(0)
        else:
            x_ = x
        return -0.5 * torch.sum(x_ ** 2, dim=-1) - 0.5 * dim * np.log(2 * np.pi)

    return log_prob


def make_rwm_kernel(*, scale: float = 1.0) -> RWMKernel:
    return RWMKernel(scale=float(scale))


def make_mala_kernel(*, step_size: float = 0.1) -> MALAKernel:
    return MALAKernel(step_size=float(step_size))


def make_flowproposal(
    dim: int,
    *,
    model: Optional[Any] = None,
    step_size: float = 0.1,
    deterministic_trace: bool = True,
    mixture_prob: float = 0.0,
    broad_scale: float = 2.0,
    integrator: str = "rk4",
) -> FlowProposal:
    return FlowProposal(
        dim=int(dim),
        model=model,
        step_size=float(step_size),
        deterministic_trace=bool(deterministic_trace),
        mixture_prob=float(mixture_prob),
        broad_scale=float(broad_scale),
        integrator=str(integrator),
    )


def make_sampler(
    *,
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    local_kernel: AbstractKernel,
    global_proposal: Optional[Any] = None,
    p_global: float = 0.2,
    inference_mode: str = "approx",
    strict_exactness: bool = False,
) -> DiffusionMH:
    return DiffusionMH(
        log_prob_fn=log_prob_fn,
        dim=int(dim),
        local_kernel=local_kernel,
        global_proposal=global_proposal,
        p_global=float(p_global),
        device="cpu",
        inference_mode=str(inference_mode),
        strict_exactness=bool(strict_exactness),
    )


def make_mog_target(*, dim: int = 2, centers=None, scale: float = 1.0) -> GaussianMixtureTarget:
    return GaussianMixtureTarget(dim=int(dim), centers=centers, scale=float(scale))


def make_banana_target(*, dim: int = 2, b: float = 0.1) -> BananaTarget:
    return BananaTarget(dim=int(dim), b=float(b))


def make_funnel_target(*, dim: int = 2) -> FunnelTarget:
    return FunnelTarget(dim=int(dim))

