"""Restless multi-armed bandit environment with HMM dynamics.

This module implements a foraging environment where sites (arms) can become
active or inactive according to a hidden Markov process. Rewards follow
Bernoulli distributions conditioned on site activation state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foraging.environments.base import BaseForagingEnv


class RestlessBanditEnv(BaseForagingEnv):
    """A restless multi-armed bandit environment with HMM dynamics.

    Models a foraging task where one site is active at a time, with structured
    transitions between active sites. The active site yields rewards with
    probability p_active, while inactive sites yield rewards with probability
    p_inactive.

    Parameters
    ----------
    n_sites : int
        Number of foraging sites (arms). Default: 2.
    reward_dist : str
        Reward distribution type. Currently only "bernoulli" is supported.
        Default: "bernoulli".
    p_active : float
        Reward probability at the active site. Default: 0.8.
    p_inactive : float
        Reward probability at inactive sites. Default: 0.0.
    transition_matrix : np.ndarray or str
        Transition matrix for active site dynamics, or a preset name.
        Presets: "uniform", "cyclic", "random_walk", "sticky".
        Default: "uniform".
    p_stay : float
        Self-transition probability used for preset matrices. Default: 0.8.
    max_active_duration : int or None
        Maximum attempts a site can remain active before forced switch.
        None disables forced switching. Default: None.
    initial_site : int or str
        Starting active site. "random" for random selection, or an integer
        index. Default: "random".
    seed : int or None
        Random seed for reproducibility. Default: None.

    Attributes
    ----------
    n_sites : int
        Number of sites.
    reward_dist : str
        Reward distribution type.
    p_active : float
        Reward probability at active site.
    p_inactive : float
        Reward probability at inactive sites.
    transition_matrix : np.ndarray
        The transition matrix for active site dynamics.
    max_active_duration : int or None
        Maximum active duration before forced switch.
    active_site : int
        Currently active site index.
    active_duration : int
        Attempts since active site last changed.
    n_attempts : int
        Total attempts made.
    last_site : int or None
        Site selected in last attempt.
    last_reward : int or None
        Reward from last attempt.
    visit_length : int
        Consecutive attempts at current site by the agent.
    history : pd.DataFrame
        Full history of attempts, rewards, active sites, and visit lengths.
    """

    VALID_REWARD_DISTS = {"bernoulli"}
    VALID_TRANSITION_PRESETS = {"uniform", "cyclic", "random_walk", "sticky"}

    def __init__(
        self,
        n_sites: int = 2,
        reward_dist: str = "bernoulli",
        p_active: float = 0.8,
        p_inactive: float = 0.0,
        transition_matrix: np.ndarray | str = "uniform",
        p_stay: float = 0.8,
        max_active_duration: int | None = None,
        initial_site: int | str = "random",
        seed: int | None = None,
    ) -> None:
        # Validate reward distribution
        if reward_dist not in self.VALID_REWARD_DISTS:
            raise ValueError(
                f"Invalid reward_dist '{reward_dist}'. "
                f"Must be one of {self.VALID_REWARD_DISTS}"
            )

        # Store configuration
        self.reward_dist = reward_dist
        self.p_active = p_active
        self.p_inactive = p_inactive
        self.max_active_duration = max_active_duration
        self.p_stay = p_stay
        self._initial_site = initial_site

        # Initialize base class (sets up RNG and tracking)
        super().__init__(n_sites=n_sites, seed=seed)

        # Build or validate transition matrix
        self.transition_matrix = self._build_transition_matrix(transition_matrix)

        # Initialize environment-specific state
        self._initialize_env_state()

    def _build_transition_matrix(
        self, transition_matrix: np.ndarray | str
    ) -> np.ndarray:
        """Build or validate transition matrix."""
        if isinstance(transition_matrix, str):
            if transition_matrix not in self.VALID_TRANSITION_PRESETS:
                raise ValueError(
                    f"Invalid preset '{transition_matrix}'. "
                    f"Must be one of {self.VALID_TRANSITION_PRESETS}"
                )
            return self._create_preset_matrix(transition_matrix)
        else:
            return self._validate_custom_matrix(transition_matrix)

    def _create_preset_matrix(self, preset: str) -> np.ndarray:
        """Create a transition matrix from a preset name."""
        n = self.n_sites

        if preset == "uniform":
            T = np.full((n, n), (1 - self.p_stay) / (n - 1) if n > 1 else 1.0)
            np.fill_diagonal(T, self.p_stay if n > 1 else 1.0)

        elif preset == "cyclic":
            T = np.zeros((n, n))
            for i in range(n):
                T[i, i] = self.p_stay
                T[i, (i + 1) % n] = 1 - self.p_stay

        elif preset == "random_walk":
            T = np.zeros((n, n))
            if n == 1:
                T[0, 0] = 1.0
            elif n == 2:
                T = np.full((2, 2), (1 - self.p_stay))
                np.fill_diagonal(T, self.p_stay)
            else:
                for i in range(n):
                    T[i, i] = self.p_stay
                    left = (i - 1) % n
                    right = (i + 1) % n
                    T[i, left] = (1 - self.p_stay) / 2
                    T[i, right] = (1 - self.p_stay) / 2

        elif preset == "sticky":
            sticky_p_stay = max(self.p_stay, 0.9)
            T = np.full((n, n), (1 - sticky_p_stay) / (n - 1) if n > 1 else 1.0)
            np.fill_diagonal(T, sticky_p_stay if n > 1 else 1.0)

        return T

    def _validate_custom_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Validate a custom transition matrix."""
        matrix = np.asarray(matrix, dtype=float)

        if matrix.shape != (self.n_sites, self.n_sites):
            raise ValueError(
                f"Transition matrix shape {matrix.shape} does not match "
                f"n_sites ({self.n_sites}, {self.n_sites})"
            )

        row_sums = matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError(
                f"Transition matrix rows must sum to 1. Got row sums: {row_sums}"
            )

        return matrix

    def _initialize_env_state(self) -> None:
        """Initialize environment-specific state variables."""
        # Set initial active site
        if self._initial_site == "random":
            self.active_site = self._rng.integers(0, self.n_sites)
        else:
            if not isinstance(self._initial_site, int):
                raise ValueError(
                    f"initial_site must be 'random' or an integer, "
                    f"got {type(self._initial_site)}"
                )
            if not 0 <= self._initial_site < self.n_sites:
                raise ValueError(
                    f"initial_site {self._initial_site} out of range "
                    f"[0, {self.n_sites})"
                )
            self.active_site = self._initial_site

        self.active_duration = 0

    def reset(self, seed: int | None = None) -> None:
        """Reset the environment to initial state.

        Parameters
        ----------
        seed : int or None
            New random seed. If None, continues with current RNG state.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._initialize_tracking()
        self._initialize_env_state()

    def step(self, site: int) -> tuple[int, dict]:
        """Execute one attempt at the specified site.

        Parameters
        ----------
        site : int
            Index of the site to attempt.

        Returns
        -------
        reward : int
            The reward received (0 or 1 for Bernoulli).
        info : dict
            Additional information:
            - "active_site": which site was active during this attempt
            - "site_switched": whether the active site changed after this attempt
            - "visit_length": current visit length at the attempted site
        """
        if not 0 <= site < self.n_sites:
            raise ValueError(f"Site {site} out of range [0, {self.n_sites})")

        # Record active site at time of attempt
        active_at_attempt = self.active_site

        # Generate reward
        reward = self._generate_reward(site)

        # Update visit tracking
        self._update_visit_tracking(site)

        # Record to history
        self._record_attempt(site, reward, active_at_attempt, self.visit_length)

        # Update state
        self.last_site = site
        self.last_reward = reward
        self.n_attempts += 1
        self.active_duration += 1

        # Execute state transition
        old_active = self.active_site
        self._transition()

        # Check for forced switch
        if (
            self.max_active_duration is not None
            and self.active_duration >= self.max_active_duration
            and self.active_site == old_active
        ):
            self._force_transition()

        # Track if active site switched
        site_switched = self.active_site != old_active
        if site_switched:
            self.active_duration = 0

        return reward, {
            "active_site": active_at_attempt,
            "site_switched": site_switched,
            "visit_length": self.visit_length,
        }

    def _generate_reward(self, site: int) -> int:
        """Generate reward based on current active site."""
        if self.reward_dist == "bernoulli":
            p = self.p_active if site == self.active_site else self.p_inactive
            return int(self._rng.random() < p)
        else:
            raise ValueError(f"Unknown reward distribution: {self.reward_dist}")

    def _transition(self) -> None:
        """Execute one state transition according to the transition matrix."""
        probs = self.transition_matrix[self.active_site]
        self.active_site = self._rng.choice(self.n_sites, p=probs)

    def _force_transition(self) -> None:
        """Force transition to a different site."""
        if self.n_sites == 1:
            return

        probs = self.transition_matrix[self.active_site].copy()
        probs[self.active_site] = 0

        # If all other probabilities are zero, use uniform over other sites
        if probs.sum() == 0:
            probs = np.ones(self.n_sites)
            probs[self.active_site] = 0
            probs = probs / probs.sum()
        else:
            probs = probs / probs.sum()

        self.active_site = self._rng.choice(self.n_sites, p=probs)
        self.active_duration = 0

    def generate_world(self, n_attempts: int) -> pd.DataFrame:
        """Pre-generate the latent world state independent of agent choices.

        Generates the sequence of active sites and pre-samples reward outcomes
        at all sites for each attempt. This allows counterfactual analysis
        ("what if I had chosen differently?") and testing multiple policies
        on the same environment realization.

        Parameters
        ----------
        n_attempts : int
            Number of attempts to generate.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - "active_site": which site was active at each attempt
            - "reward_0", "reward_1", ...: pre-sampled reward for each site
        """
        # Store current state to restore later
        original_rng_state = self._rng.bit_generator.state
        original_active_site = self.active_site
        original_active_duration = self.active_duration

        # Reset environment state for generation
        self._initialize_env_state()

        # Pre-allocate arrays
        active_sites = np.zeros(n_attempts, dtype=int)
        rewards = np.zeros((n_attempts, self.n_sites), dtype=int)

        for t in range(n_attempts):
            # Record current active site
            active_sites[t] = self.active_site

            # Pre-sample rewards at all sites
            for site in range(self.n_sites):
                p = self.p_active if site == self.active_site else self.p_inactive
                rewards[t, site] = int(self._rng.random() < p)

            # Execute state transition
            old_active = self.active_site
            self._transition()

            # Check for forced switch
            self.active_duration += 1
            if (
                self.max_active_duration is not None
                and self.active_duration >= self.max_active_duration
                and self.active_site == old_active
            ):
                self._force_transition()

            # Reset duration if switched
            if self.active_site != old_active:
                self.active_duration = 0

        # Build DataFrame
        data = {"active_site": active_sites}
        for site in range(self.n_sites):
            data[f"reward_{site}"] = rewards[:, site]

        # Restore original state
        self._rng.bit_generator.state = original_rng_state
        self.active_site = original_active_site
        self.active_duration = original_active_duration

        return pd.DataFrame(data)

