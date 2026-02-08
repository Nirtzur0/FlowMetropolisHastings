from __future__ import annotations

import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def save_pickle_checkpoint(path: str | Path, payload: Any) -> None:
    """Save a checkpoint using pickle.

    Notes:
    - Intended for local use and tests.
    - Do not load untrusted pickle files.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload) and not isinstance(payload, type):
        payload = asdict(payload)
    p.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def load_pickle_checkpoint(path: str | Path) -> Any:
    p = Path(path)
    return pickle.loads(p.read_bytes())
