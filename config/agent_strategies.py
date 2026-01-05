"""Evidence accumulation strategy presets for BayesianForagingAgent.

Each strategy defines parameters for the integrate-and-reset mechanism:
    x_new[site] = g * x_old[site] + c

Strategies capture different assumptions about the environment and
how evidence should accumulate over time.

Usage:
    from config.agent_strategies import STANDARD, RESET, FORGETTING
    agent = BayesianForagingAgent(n_sites=4, **STANDARD)
"""

import numpy as np

# Standard Bayesian reward counting
# - Accumulates all rewards observed at each site
# - Failures provide no information (c_fail=0)
# - Pure conjugate Dirichlet-Multinomial update
# - Use when: Inactive sites never reward (p_inactive ≈ 0)
STANDARD = {
    'g_reward': 1.0,
    'c_reward': 1.0,
    'g_fail': 1.0,
    'c_fail': 0.0,
    'evidence_transform': None,
    'evidence_decay': 1.0,
}

# Reset on reward (Mainen-style)
# - Rewards reset evidence to high value (site is good NOW)
# - Evidence decays without rewards
# - Captures non-stationary environments where active site switches
# - Use when: Want recency weighting, rewards indicate current state
RESET = {
    'g_reward': 0.0,
    'c_reward': 10.0,
    'g_fail': 0.9,
    'c_fail': 0.0,
    'evidence_transform': None,
    'evidence_decay': 1.0,
}

# Exponential forgetting
# - Old rewards decay exponentially (recency weighting)
# - Recent evidence weighted more heavily than distant past
# - Gradual adaptation to changing reward contingencies
# - Use when: Non-stationary environments, need to track recent trends
FORGETTING = {
    'g_reward': 0.95,
    'c_reward': 1.0,
    'g_fail': 0.95,
    'c_fail': 0.0,
    'evidence_transform': None,
    'evidence_decay': 1.0,
}

# Negative evidence with sigmoid transform
# - Tracks failures (negative evidence) since last reward
# - Rewards reset failure count to zero
# - Sigmoid transform to bounded [0, C] evidence
# - Smooth, bounded response to failure accumulation
# - Use when: Want graded evidence decrease with failures
def sigmoid_transform(x, C=10.0, tau=2.0):
    """Sigmoid transform: evidence = C / (1 + exp(x/tau))

    Parameters
    ----------
    x : np.ndarray
        Failure counts per site
    C : float
        Maximum evidence value (at x=0)
    tau : float
        Temperature controlling sigmoid steepness

    Returns
    -------
    np.ndarray
        Transformed evidence in [0, C]
    """
    return C / (1.0 + np.exp(x / tau))

NEGATIVE_SIGMOID = {
    'g_reward': 0.0,
    'c_reward': 0.0,
    'g_fail': 1.0,
    'c_fail': 1.0,
    'evidence_transform': sigmoid_transform,
    'evidence_decay': 1.0,
}

# Negative evidence with linear clipping
# - Tracks failures linearly
# - Rewards reset to zero
# - Linear decay: evidence = max(0, C - failures)
# - Simple, interpretable negative evidence
# - Use when: Want linear, interpretable failure penalty
def linear_clip_transform(x, C=10.0):
    """Linear clipped transform: evidence = max(0, C - x)

    Parameters
    ----------
    x : np.ndarray
        Failure counts per site
    C : float
        Initial evidence value

    Returns
    -------
    np.ndarray
        Transformed evidence in [0, C]
    """
    return np.maximum(0, C - x)

NEGATIVE_LINEAR = {
    'g_reward': 0.0,
    'c_reward': 0.0,
    'g_fail': 1.0,
    'c_fail': 1.0,
    'evidence_transform': linear_clip_transform,
    'evidence_decay': 1.0,
}
