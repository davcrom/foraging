"""Base class for foraging agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseForagingAgent(ABC):
    """Abstract base class for foraging agents.

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(self, n_sites: int, seed: int | None = None) -> None:
        if n_sites < 1:
            raise ValueError(f"n_sites must be >= 1, got {n_sites}")

        self.n_sites = n_sites
        self._rng = np.random.default_rng(seed)
        self.current_site: int | None = None

    @abstractmethod
    def reset(self) -> None:
        """Reset agent to initial state."""
        pass

    @abstractmethod
    def observe(self, site: int, reward: int) -> None:
        """Update agent after observing outcome at a site."""
        pass

    @abstractmethod
    def act(self) -> int:
        """Choose which site to visit."""
        pass

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return serializable agent state."""
        pass

    @abstractmethod
    def set_state(self, state: dict[str, Any]) -> None:
        """Restore agent state from dict."""
        pass
