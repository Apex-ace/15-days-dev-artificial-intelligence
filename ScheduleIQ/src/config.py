"""Shared scheduling and optimization parameters."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    repeat_weight: int = 4
    balance_weight: int = 3
    gap_weight: int = 1
    seed: int = 42
    restarts: int = 12
    iterations: int = 12000
    time_limit: float = 15.0

    def __post_init__(self):
        for name in ("repeat_weight", "balance_weight", "gap_weight", "restarts", "iterations", "seed"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.restarts < 1 or not 0 < self.time_limit < float("inf"):
            raise ValueError("Use at least one restart and a positive finite time limit")
