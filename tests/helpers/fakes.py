from __future__ import annotations

import torch
import torch.nn as nn


class ZeroVelocity(nn.Module):
    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:  # noqa: ARG002
        return torch.zeros_like(x)


class LinearVelocity(nn.Module):
    def __init__(self, a: float):
        super().__init__()
        self.a = float(a)

    def forward(self, x: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:  # noqa: ARG002
        return self.a * x


class NormalProposal:
    """
    Deterministic (seeded) independent proposal with matching log_prob to a standard normal target.
    Useful for sampler/orchestrator tests where global moves should accept with probability 1.
    """

    def __init__(self, dim: int):
        self.dim = int(dim)

    def sample(self, n: int) -> torch.Tensor:
        return torch.randn(int(n), self.dim)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return -0.5 * torch.sum(x ** 2, dim=1) - 0.5 * self.dim * torch.log(torch.tensor(2.0 * torch.pi))

    # Delayed acceptance interface
    log_prob_cheap = log_prob
    log_prob_exact = log_prob

