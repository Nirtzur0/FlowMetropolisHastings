from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TargetConfig(BaseModel):
    # Keep artifacts forward-compatible with additive fields in persisted payloads.
    model_config = ConfigDict(extra="ignore")

    kind: Literal["std_normal", "mixture_4"]
    dim: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_kind_specific_fields(self) -> TargetConfig:
        if self.kind == "std_normal" and self.dim is None:
            raise ValueError("target.dim is required when target.kind is 'std_normal'")
        if self.kind == "mixture_4" and self.dim not in (None, 2):
            raise ValueError("target.dim must be omitted or set to 2 for target.kind 'mixture_4'")
        return self

    def resolved_dim(self) -> int:
        if self.kind == "mixture_4":
            return 2
        if self.dim is None:
            raise ValueError("target.dim is required when target.kind is 'std_normal'")
        return int(self.dim)


class MFMCLIConfig(BaseModel):
    # Keep artifacts forward-compatible with additive fields in persisted payloads.
    model_config = ConfigDict(extra="ignore")

    n_steps: int = Field(..., ge=1)
    n_chains: int = Field(..., ge=1)
    kq: int = Field(default=9, ge=0)
    local_step_size: float = Field(default=0.1, gt=0.0)
    enable_tempering: bool = True
    ess_frac: float = Field(default=0.95, gt=0.0, le=1.0)
    max_bisect_iter: int = Field(default=50, ge=1)
    global_kernel_kind: Literal["rwmh", "imh"] = "rwmh"
    checkpoint_every: int = Field(default=0, ge=0)


class CLIRunConfig(BaseModel):
    seed: int = Field(default=0, ge=0)
    output_dir: str = Field(..., min_length=1)
    target: TargetConfig
    mfm: MFMCLIConfig

    @field_validator("output_dir")
    @classmethod
    def _validate_output_dir_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("output_dir must not be blank")
        return value


class RunArtifactConfig(BaseModel):
    # Persisted artifact consumers should ignore additive fields by default.
    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["v1"] = "v1"
    seed: int = Field(..., ge=0)
    output_dir: str = Field(..., min_length=1)
    target: TargetConfig
    mfm: MFMCLIConfig
    resolved_target_dim: int = Field(..., ge=1)
    checkpoint_dir: str | None = None


class MetricRecord(BaseModel):
    # Metrics readers should tolerate additive fields for schema evolution.
    model_config = ConfigDict(extra="ignore")

    step: int = Field(..., ge=1)
    beta: float
    flow_loss: float
    local_accept_rate: float | None = None
    global_accept_rate: float | None = None

    @field_validator("beta")
    @classmethod
    def _validate_beta_range(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("beta must be finite")
        if not (0.0 <= value <= 1.0):
            raise ValueError("beta must be in [0, 1]")
        return value

    @field_validator("flow_loss")
    @classmethod
    def _validate_flow_loss_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("flow_loss must be finite")
        return value

    @field_validator("local_accept_rate", "global_accept_rate")
    @classmethod
    def _validate_accept_rate(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not math.isfinite(value):
            raise ValueError("accept rate must be finite or null")
        if not (0.0 <= value <= 1.0):
            raise ValueError("accept rate must be in [0, 1]")
        return value
