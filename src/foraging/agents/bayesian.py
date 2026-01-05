"""Bayesian foraging agent with INTEGRATE-AND-RESET + Dirichlet inference."""

from __future__ import annotations

from typing import Any

import numpy as np

from foraging.agents.base import BaseForagingAgent


class BayesianForagingAgent(BaseForagingAgent):
    """Bayesian RL agent for hidden Markov restless bandit foraging.

    Two-level inference:
    - Level 1: Site activity belief via INTEGRATE-AND-RESET + Dirichlet
    - Level 2: Transition matrix via Dirichlet-Multinomial

    Parameters
    ----------
    n_sites : int
        Number of foraging sites.
    g_reward : float
        Gain on reward (0=reset, 1=accumulate).
    g_fail : float
        Gain on failure.
    c_reward : float
        Evidence contribution from reward.
    c_fail : float
        Evidence contribution from failure.
    tau : float
        Evidence temperature for exp(-x/τ) transform.
    alpha_0 : float
        Dirichlet prior concentration (sparseness).
    T_alpha_0 : float
        Transition matrix prior concentration.
    x_decay : float
        Decay factor for evidence at non-visited sites (0-1). 1.0 = no decay,
        0.95 = moderate decay. Represents growing uncertainty about sites
        not recently visited.
    beta : float
        Decision temperature (0=greedy, 1=sample, >1=explore).
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_sites: int,
        g_reward: float = 0.0,
        g_fail: float = 1.0,
        c_reward: float = 0.0,
        c_fail: float = 1.0,
        tau: float = 1.0,
        alpha_0: float = 0.1,
        T_alpha_0: float = 1.0,
        x_decay: float = 1.0,
        beta: float = 1.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(n_sites=n_sites, seed=seed)

        # Parameter validation (AC10-AC13)
        if tau <= 0:
            raise ValueError(f"tau must be > 0, got {tau}")
        if alpha_0 <= 0:
            raise ValueError(f"alpha_0 must be > 0, got {alpha_0}")
        if T_alpha_0 <= 0:
            raise ValueError(f"T_alpha_0 must be > 0, got {T_alpha_0}")
        if not 0 <= x_decay <= 1:
            raise ValueError(f"x_decay must be in [0, 1], got {x_decay}")

        # INTEGRATE-AND-RESET parameters
        self.g_reward = g_reward
        self.g_fail = g_fail
        self.c_reward = c_reward
        self.c_fail = c_fail

        # Dirichlet parameters
        self.tau = tau
        self.alpha_0 = alpha_0
        self.T_alpha_0 = T_alpha_0
        self.x_decay = x_decay  # Evidence decay for non-visited sites

        # Decision parameter
        self.beta = beta

        # Initialize state
        self.reset()

    def reset(self) -> None:
        """Reset agent to initial state."""
        self.x = np.zeros(self.n_sites)
        self.T_alpha = self.T_alpha_0 * np.ones((self.n_sites, self.n_sites))
        self._update_belief()
        self.current_site = None
        self._pi_previous = self.belief.copy()

    def _update_belief(self) -> None:
        """Compute belief from evidence and transitions."""
        # Step 2: Transform to pseudo-counts
        pseudo_counts = np.exp(-self.x / self.tau)

        # Step 3: Dirichlet-Multinomial update
        alpha = self.alpha_0 + pseudo_counts
        pi_posterior = alpha / alpha.sum()

        # Step 4: Predict through transitions
        self.belief = self.expected_T.T @ pi_posterior

    @property
    def expected_T(self) -> np.ndarray:
        """Expected transition matrix E[T]."""
        row_sums = self.T_alpha.sum(axis=1, keepdims=True)
        return self.T_alpha / row_sums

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

        # Store previous belief for transition learning
        self._pi_previous = self.belief.copy()

        # Decay evidence for NON-VISITED sites (uncertainty grows over time)
        if self.x_decay < 1.0:
            decay_mask = np.ones(self.n_sites, dtype=bool)
            decay_mask[site] = False
            self.x[decay_mask] *= self.x_decay

        # Step 1: INTEGRATE-AND-RESET at visited site
        if reward:
            self.x[site] = self.g_reward * self.x[site] + self.c_reward
            # Update transition matrix (belief-weighted)
            self.T_alpha[:, site] += self._pi_previous
        else:
            self.x[site] = self.g_fail * self.x[site] + self.c_fail

        # Update belief
        self._update_belief()

    def act(self) -> int:
        """Choose which site to visit via temperature-controlled sampling.

        Returns
        -------
        int
            The site index to visit.
        """
        if self.beta == 0:
            self.current_site = int(np.argmax(self.belief))
            return self.current_site

        # Compute temperature-controlled probabilities in log space for numerical stability
        with np.errstate(divide="ignore"):
            log_belief = np.where(self.belief > 0, np.log(self.belief), -np.inf)

        # Scale by temperature and normalize (subtract max for numerical stability)
        log_p = log_belief / self.beta
        max_log_p = np.max(log_p[self.belief > 0])
        log_p = log_p - max_log_p

        # Convert back to probability space and normalize
        p = np.where(self.belief > 0, np.exp(log_p), 0.0)
        p = p / p.sum()

        self.current_site = self._rng.choice(self.n_sites, p=p)
        return self.current_site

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
