"""Simulation utilities for running agent-environment interactions."""

from __future__ import annotations

from typing import Callable, TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from foraging.environments.base import BaseForagingEnv


def simulate_session(
    env: BaseForagingEnv,
    n_attempts: int,
    policy: Callable[[BaseForagingEnv], int] | None = None,
    reset: bool = True,
) -> pd.DataFrame:
    """Run an agent-environment interaction session.

    This function separates the concern of running a policy through an
    environment from the environment itself.

    Parameters
    ----------
    env : BaseForagingEnv
        The environment to simulate.
    n_attempts : int
        Number of attempts to simulate.
    policy : callable or None
        Function that takes the environment and returns a site index.
        Signature: policy(env) -> int
        If None, uses random uniform policy over sites.
    reset : bool
        Whether to reset the environment before simulation. Default: True.

    Returns
    -------
    pd.DataFrame
        The environment's history after simulation, with columns:
        - "attempt": sites attempted
        - "reward": rewards received
        - "active_site": which site was active at each attempt
        - "visit_length": visit length at each attempt

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import simulate_session
    >>> env = RestlessBanditEnv(n_sites=3, seed=42)
    >>> # Random policy
    >>> df = simulate_session(env, n_attempts=100)
    >>> # Custom policy (always choose site 0)
    >>> df = simulate_session(env, n_attempts=100, policy=lambda e: 0)
    """
    if reset:
        env.reset()

    if policy is None:
        policy = lambda e: e._rng.integers(0, e.n_sites)

    for _ in range(n_attempts):
        site = policy(env)
        env.step(site)

    return env.history
