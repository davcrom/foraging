"""Simulation utilities for running agent-environment interactions."""

from __future__ import annotations

from typing import Callable, TYPE_CHECKING

import numpy as np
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


def compute_visit_stats(history: pd.DataFrame) -> pd.DataFrame:
    """Compute visit-level statistics from session history.

    A "visit" is a contiguous sequence of attempts at the same site.

    Parameters
    ----------
    history : pd.DataFrame
        Session history with columns: "attempt" (site visited), "reward",
        "active_site".

    Returns
    -------
    pd.DataFrame
        Visit-level statistics with columns:
        - "site": which site was visited
        - "start": attempt index where visit started
        - "end": attempt index where visit ended
        - "duration": number of attempts in visit
        - "rewards": total rewards obtained during visit
        - "failures_before_leave": consecutive failures before leaving
        - "was_active": whether site was active at visit start
        - "found_active": whether agent found the active site during visit

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import simulate_session, compute_visit_stats
    >>> env = RestlessBanditEnv(n_sites=3, seed=42)
    >>> history = simulate_session(env, n_attempts=100)
    >>> visits = compute_visit_stats(history)
    """
    if len(history) == 0:
        return pd.DataFrame(columns=[
            "site", "start", "end", "duration", "rewards",
            "failures_before_leave", "was_active", "found_active"
        ])

    visits = []
    sites = history["attempt"].values
    rewards = history["reward"].values
    active_sites = history["active_site"].values

    # Find visit boundaries (where site changes)
    start = 0
    for i in range(1, len(sites) + 1):
        if i == len(sites) or sites[i] != sites[start]:
            # End of visit
            site = sites[start]
            end = i - 1
            duration = i - start
            visit_rewards = rewards[start:i].sum()

            # Count consecutive failures before leaving
            failures_before_leave = 0
            for j in range(i - 1, start - 1, -1):
                if rewards[j] == 0:
                    failures_before_leave += 1
                else:
                    break

            was_active = active_sites[start] == site
            found_active = any(active_sites[start:i] == site)

            visits.append({
                "site": site,
                "start": start,
                "end": end,
                "duration": duration,
                "rewards": visit_rewards,
                "failures_before_leave": failures_before_leave,
                "was_active": was_active,
                "found_active": found_active,
            })

            start = i

    return pd.DataFrame(visits)


def compute_search_stats(history: pd.DataFrame) -> pd.DataFrame:
    """Compute statistics about searching for the active site.

    For each time the agent arrives at the active site, computes how many
    attempts at other sites preceded the arrival.

    Parameters
    ----------
    history : pd.DataFrame
        Session history with columns: "attempt" (site visited), "reward",
        "active_site".

    Returns
    -------
    pd.DataFrame
        Search statistics with columns:
        - "arrival_time": attempt index when agent arrived at active site
        - "search_length": number of attempts at other sites before arrival
        - "sites_tried": number of unique sites tried before arrival

    Examples
    --------
    >>> from foraging.environments import RestlessBanditEnv
    >>> from foraging.utils import simulate_session, compute_search_stats
    >>> env = RestlessBanditEnv(n_sites=3, seed=42)
    >>> history = simulate_session(env, n_attempts=100)
    >>> searches = compute_search_stats(history)
    """
    if len(history) == 0:
        return pd.DataFrame(columns=["arrival_time", "search_length", "sites_tried"])

    sites = history["attempt"].values
    active_sites = history["active_site"].values

    searches = []
    search_start = 0
    sites_tried = set()

    for i in range(len(sites)):
        at_active = sites[i] == active_sites[i]

        if at_active:
            # Arrived at active site
            search_length = i - search_start
            searches.append({
                "arrival_time": i,
                "search_length": search_length,
                "sites_tried": len(sites_tried),
            })
            # Reset search
            search_start = i + 1
            sites_tried = set()
        else:
            sites_tried.add(sites[i])

    return pd.DataFrame(searches)
