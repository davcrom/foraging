"""Base class for foraging environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import pandas as pd


class BaseForagingEnv(ABC):
    """Abstract base class for foraging environments.

    Provides common functionality for session generation and history tracking.
    Subclasses must implement step() and reset() methods.

    Attributes
    ----------
    n_sites : int
        Number of foraging sites.
    n_attempts : int
        Total number of attempts made.
    last_site : int or None
        Site selected in the last attempt.
    last_reward : int or None
        Reward from the last attempt.
    visit_length : int
        Consecutive attempts at the current site.
    """

    def __init__(self, n_sites: int, seed: int | None = None) -> None:
        self.n_sites = n_sites
        self._rng = np.random.default_rng(seed)
        self._initialize_tracking()

    def _initialize_tracking(self) -> None:
        """Initialize tracking variables. Called by reset()."""
        self.n_attempts = 0
        self.last_site: int | None = None
        self.last_reward: int | None = None
        self.visit_length = 0
        self._history_attempts: list[int] = []
        self._history_rewards: list[int] = []
        self._history_active_sites: list[int] = []
        self._history_visit_lengths: list[int] = []

    def _update_visit_tracking(self, site: int) -> None:
        """Update visit length based on site choice."""
        if self.last_site == site:
            self.visit_length += 1
        else:
            self.visit_length = 1

    def _record_attempt(
        self, site: int, reward: int, active_site: int, visit_length: int
    ) -> None:
        """Record an attempt to history."""
        self._history_attempts.append(site)
        self._history_rewards.append(reward)
        self._history_active_sites.append(active_site)
        self._history_visit_lengths.append(visit_length)

    @property
    def history(self) -> pd.DataFrame:
        """Full history of the session as a DataFrame."""
        return pd.DataFrame({
            "attempt": self._history_attempts,
            "reward": self._history_rewards,
            "active_site": self._history_active_sites,
            "visit_length": self._history_visit_lengths,
        })

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reset the environment to initial state."""
        pass

    @abstractmethod
    def step(self, site: int) -> tuple[int, dict]:
        """Execute one attempt at the specified site."""
        pass

    def generate_session(
        self, n_attempts: int, policy: Callable[[BaseForagingEnv], int] | None = None
    ) -> pd.DataFrame:
        """Pre-generate an entire session.

        Parameters
        ----------
        n_attempts : int
            Number of attempts to generate.
        policy : callable or None
            Function that takes the environment and returns a site index.
            If None, uses random uniform policy.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: attempt, reward, active_site, visit_length
        """
        self.reset()

        if policy is None:
            policy = lambda env: env._rng.integers(0, env.n_sites)

        for _ in range(n_attempts):
            site = policy(self)
            self.step(site)

        return self.history
