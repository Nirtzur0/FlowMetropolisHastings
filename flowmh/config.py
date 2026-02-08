from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field


class MALAConfig(BaseModel):
    step_size: float = Field(..., gt=0)


class RunConfig(BaseModel):
    n_steps: int = Field(..., ge=1)
    n_chains: int = Field(..., ge=1)
    mala: MALAConfig


TraceEstimator = Literal["hutchinson", "exact"]
GlobalKernelKind = Literal["rwmh", "imh"]


@dataclass(frozen=True, slots=True)
class VectorFieldNetConfig:
    fourier_dim: int = 128
    fourier_std: float = 1.0
    hidden_x: tuple[int, ...] = (128, 128)
    hidden_t: tuple[int, ...] = (128, 128)
    hidden_xt: tuple[int, ...] = (128, 128)
    nonlinearity: str = "relu"
    grad_clip: float | None = None


@dataclass(frozen=True, slots=True)
class FlowTrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    sigma_min: float = 1e-4


@dataclass(frozen=True, slots=True)
class CNFConfig:
    num_time_steps: int = 2
    rtol: float = 1e-5
    atol: float = 1e-5
    mxstep: int = 1_000
    trace_estimator: TraceEstimator = "hutchinson"
    hutchinson_samples: int = 1


@dataclass(frozen=True, slots=True)
class GlobalFlowKernelConfig:
    kind: GlobalKernelKind = "rwmh"
    step_scale: float | None = None  # if None, use 2.38/sqrt(dim)


@dataclass(frozen=True, slots=True)
class ESSTemperingConfig:
    ess_frac: float = 0.95
    max_bisect_iter: int = 50
    tol: float = 1e-6


@dataclass(frozen=True, slots=True)
class MFMConfig:
    n_steps: int
    n_chains: int
    dim: int
    kq: int  # number of local steps between global steps (global every kq+1)
    local_step_size: float
    tempering: ESSTemperingConfig = field(default_factory=ESSTemperingConfig)
    enable_tempering: bool = True
    flow_net: VectorFieldNetConfig = field(default_factory=VectorFieldNetConfig)
    flow_train: FlowTrainingConfig = field(default_factory=FlowTrainingConfig)
    cnf: CNFConfig = field(default_factory=CNFConfig)
    global_kernel: GlobalFlowKernelConfig = field(default_factory=GlobalFlowKernelConfig)
    checkpoint_dir: str | None = None
    checkpoint_every: int = 0  # 0 disables
