"""Bayesian foraging agent with integrate-and-reset evidence accumulation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from foraging.agents.base import BaseForagingAgent


class BayesianForagingAgent(BaseForagingAgent):
    """Bayesian RL agent for restless bandit foraging.

    Uses Dirichlet-Multinomial inference with flexible integrate-and-reset
    evidence accumulation and optional Thompson sampling.

    Two-level inference:
    - Level 1: Site activity belief via Dirichlet inference
    - Level 2: Transition dynamics via Dirichlet-Multinomial

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    g_reward : float, default=1.0
        Evidence gain on reward (1=accumulate, 0=reset).
    c_reward : float, default=1.0
        Evidence increment on reward.
    g_fail : float, default=1.0
        Evidence gain on failure.
    c_fail : float, default=0.0
        Evidence increment on failure.
    alpha_0 : float, default=0.1
        Dirichlet prior concentration (fixed).
    T_alpha_0 : float, default=1.0
        Transition prior concentration (fixed).
    T_decay : float, default=1.0
        Transition evidence decay rate [0, 1]. Applied in observe().
    beta : float, default=1.0
        Softmax temperature (0=greedy, >1=explore).
    thompson_sampling_belief : bool, default=True
        Sample π ~ Dirichlet(α) vs use E[π].
    thompson_sampling_transitions : bool, default=True
        Sample T ~ Dirichlet vs use E[T].
    evidence_transform : callable or None, default=None
        Transform x to evidence (None=identity).
    evidence_decay : float, default=1.0
        Uniform decay rate for all evidence [0, 1].
    seed : int or None, default=None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_sites: int,
        g_reward: float = 1.0,
        c_reward: float = 1.0,
        g_fail: float = 1.0,
        c_fail: float = 0.0,
        alpha_0: float = 0.1,
        T_alpha_0: float = 1.0,
        T_decay: float = 1.0,
        beta: float = 1.0,
        thompson_sampling_belief: bool = True,
        thompson_sampling_transitions: bool = True,
        evidence_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        evidence_decay: float = 1.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(n_sites=n_sites, seed=seed)

        # Parameter validation
        if alpha_0 <= 0:
            raise ValueError(f"alpha_0 must be > 0, got {alpha_0}")
        if T_alpha_0 <= 0:
            raise ValueError(f"T_alpha_0 must be > 0, got {T_alpha_0}")
        if not 0 <= T_decay <= 1:
            raise ValueError(f"T_decay must be in [0, 1], got {T_decay}")
        if not 0 <= evidence_decay <= 1:
            raise ValueError(
                f"evidence_decay must be in [0, 1], got {evidence_decay}"
            )
        if evidence_transform is not None and not callable(evidence_transform):
            raise TypeError(
                f"evidence_transform must be callable or None, "
                f"got {type(evidence_transform)}"
            )

        # Integrate-and-reset parameters
        self.g_reward = g_reward
        self.c_reward = c_reward
        self.g_fail = g_fail
        self.c_fail = c_fail

        # Dirichlet parameters
        self.alpha_0 = alpha_0
        self.T_alpha_0 = T_alpha_0
        self.T_decay = T_decay

        # Decision parameters
        self.beta = beta
        self.thompson_sampling_belief = thompson_sampling_belief
        self.thompson_sampling_transitions = thompson_sampling_transitions

        # Evidence parameters
        self.evidence_transform = evidence_transform
        self.evidence_decay = evidence_decay

        # Initialize state
        self.reset()

    def reset(self) -> None:
        """Reset agent to initial state."""
        self.x = np.zeros(self.n_sites)
        self.T_alpha = self.T_alpha_0 * np.ones((self.n_sites, self.n_sites))
        self._compute_belief()
        self.current_site = None
        self._pi_previous = self.belief.copy()

    def _compute_belief(self) -> None:
        """Compute belief from current evidence and transitions."""
        # Apply optional transform
        if self.evidence_transform is not None:
            evidence = self.evidence_transform(self.x)
        else:
            evidence = self.x

        # Compute Dirichlet posterior
        alpha = self.alpha_0 + evidence

        # Sample or use mean
        if self.thompson_sampling_belief:
            pi = self._rng.dirichlet(alpha)
        else:
            pi = alpha / alpha.sum()

        # Get transition matrix
        if self.thompson_sampling_transitions:
            T = self.sample_T()
        else:
            T = self.expected_T

        # Forward prediction
        self.belief = T.T @ pi

    @property
    def expected_T(self) -> np.ndarray:
        """Expected transition matrix E[T]."""
        row_sums = self.T_alpha.sum(axis=1, keepdims=True)
        return self.T_alpha / row_sums

    def act(self) -> int:
        """Choose site to visit via softmax sampling.

        Returns
        -------
        int
            The site index to visit.
        """
        # Apply uniform evidence decay
        if self.evidence_decay < 1.0:
            self.x *= self.evidence_decay

        # Store current belief for transition learning
        self._pi_previous = self.belief.copy()

        # Softmax action selection
        if self.beta == 0:
            self.current_site = int(np.argmax(self.belief))
            return self.current_site

        # Compute softmax probabilities
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_belief = np.where(self.belief > 0, np.log(self.belief), -np.inf)

        log_p = log_belief / self.beta

        # Numerical stability: subtract max before exp
        valid_mask = self.belief > 0
        if np.any(valid_mask):
            max_log_p = np.max(log_p[valid_mask])
            log_p = log_p - max_log_p

        p = np.where(self.belief > 0, np.exp(log_p), 0.0)
        p = p / p.sum()

        self.current_site = self._rng.choice(self.n_sites, p=p)
        return self.current_site

    def observe(self, site: int, reward: int) -> None:
        """Update agent after observing outcome.

        Parameters
        ----------
        site : int
            The site that was visited.
        reward : int
            The reward received (0 or 1).
        """
        if not 0 <= site < self.n_sites:
            raise ValueError(f"Site {site} out of range [0, {self.n_sites})")

        # Apply transition decay (before update)
        if self.T_decay < 1.0:
            self.T_alpha = self.T_alpha_0 + self.T_decay * (self.T_alpha - self.T_alpha_0)

        # Update transition matrix (single entry)
        prev_site = np.argmax(self._pi_previous)
        self.T_alpha[prev_site, site] += 1.0

        # Integrate-and-reset evidence update
        if reward:
            self.x[site] = self.g_reward * self.x[site] + self.c_reward
        else:
            self.x[site] = self.g_fail * self.x[site] + self.c_fail

        # Apply lower bound
        self.x = np.maximum(0, self.x)

        # Compute new belief
        self._compute_belief()

    def sample_T(self) -> np.ndarray:
        """Sample transition matrix from Dirichlet posterior.

        Returns
        -------
        np.ndarray
            Sampled transition matrix (n_sites × n_sites).
        """
        T = np.zeros((self.n_sites, self.n_sites))
        for i in range(self.n_sites):
            T[i, :] = self._rng.dirichlet(self.T_alpha[i, :])
        return T

    def get_state(self) -> dict[str, Any]:
        """Return serializable agent state."""
        return {
            "x": self.x.copy(),
            "T_alpha": self.T_alpha.copy(),
            "belief": self.belief.copy(),
            "current_site": self.current_site,
            "_pi_previous": self._pi_previous.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore agent state from dict."""
        self.x = state["x"].copy()
        self.T_alpha = state["T_alpha"].copy()
        self.belief = state["belief"].copy()
        self.current_site = state["current_site"]
        self._pi_previous = state["_pi_previous"].copy()
