from __future__ import annotations

import numpy as np
import torch


def seed_all(seed: int) -> None:
    # Centralize seeding to avoid hidden coupling via autouse fixtures.
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

